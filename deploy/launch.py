#!/usr/bin/env python3
"""Put Hohe ASR on AWS, on spot, behind a load balancer. Idempotent.

    ./launch.py --up            # create or update everything, print the address
    ./launch.py --status
    ./launch.py --restart       # replace the machine (after new code or weights)
    ./launch.py --down          # remove it all
    ./launch.py --gpu-up        # the GPU machine (group hohe-asr-gpu), listener GPU_PORT
    ./launch.py --gpu-status
    ./launch.py --gpu-restart

The shape, and why:

**Spot, with an Auto Scaling Group.** Amazon takes the machine back with two
minutes of notice; the group notices and starts another. That group IS the
watcher, already written and already tested, so we write none. Interruption
costs a few minutes, which is acceptable here because the bot queues clips and
delivers them afterwards rather than failing.

**Internal load balancer, not public.** The only client is the bot on the app
server, in this same VPC. Keeping the balancer internal means no certificate to
issue, no DNS to own, nothing exposed to the internet, and audio that never
leaves Amazon's private network. It also gives the bot one stable address
across every spot replacement, which is the whole point.

**An instance profile, not a key.** The profile named in config.json has to
read the bucket holding the weights and the SSM parameter holding the shared
secret. Nothing else is granted, and no key travels in the user data.

The browser demo later needs a public address and a certificate. That is a
listener and a DNS record added to this, not a different design.
"""
from __future__ import annotations

import argparse
import base64
import json
import secrets
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
#: Everything particular to one AWS account lives in config.json, which is not
#: committed. Copy config.example.json, fill in your own network, and nothing
#: else in this file changes. Without it this script says what is missing
#: rather than creating things in somebody else's VPC.
CONFIG_PATH = HERE / "config.json"
if not CONFIG_PATH.exists():
    sys.exit("no deploy/config.json: copy deploy/config.example.json and fill in your own values")
CFG = json.loads(CONFIG_PATH.read_text())

PROFILE, REGION = CFG["profile"], CFG["region"]
VPC, SUBNETS = CFG["vpc"], CFG["subnets"]
#: The only thing allowed to talk to the model: the security group of whatever
#: calls it, which for us is the server the bot runs on.
CLIENT_SG = CFG["client_security_group"]
PROFILE_NAME = CFG["instance_profile"]
BUCKET = CFG["bucket"]

#: Where the weights come from, in one of two ways.
#:
#: The forward way is a CHANNEL. Set `model_bucket`, `model` and `channel` and
#: the deploy asks the release bucket which version that channel points at, then
#: pins the answer into the launch template. `channel.py` in models-bucket/ is
#: what moves a channel.
#:
#: The other way is `model_prefix`, a literal path in `bucket`. That is how this
#: has always worked and it still does, because the model in production today
#: lives in the work bucket and has never been published to the release bucket.
#: Once it is, this config moves to the channel above and the prefix goes away.
#:
#: Resolved HERE, at deploy time, and never on the instance. See the note in
#: channel.py: an instance that resolved a channel at boot would come up on a
#: different model than its siblings after a promotion, and the group would
#: serve two models with no way to tell which answered a given request.
MODEL_BUCKET = CFG.get("model_bucket")
MODEL = CFG.get("model")
CHANNEL = CFG.get("channel")
MODEL_PREFIX = CFG.get("model_prefix")
CODE_KEY = CFG.get("code_key", "hohe/serve.py")
#: Optional translation model, a CTranslate2 folder at this prefix in `bucket`
#: (the instance profile reads the work bucket, not the release bucket). Leave
#: unset and the machines serve ASR only. Moving to a GPU later is these two
#: settings plus a GPU instance type: translate_device "cuda" and
#: translate_compute_type "float16", with the float16 build.
TRANSLATE_PREFIX = CFG.get("translate_prefix", "")
TRANSLATE_DEVICE = CFG.get("translate_device", "cpu")
TRANSLATE_COMPUTE_TYPE = CFG.get("translate_compute_type", "float16" if TRANSLATE_DEVICE == "cuda" else "int8")
TRANSLATE_NAME = CFG.get("translate_name", "hohe-translate v0.1")
#: Optional romanized-Amharic converter (CTranslate2 ByT5), a folder at this prefix in `bucket`.
TRANSLIT_PREFIX = CFG.get("translit_prefix", "")
TRANSLIT_NAME = CFG.get("translit_name", "hohe-romanized v0.1")
#: English speech for the app interpreter (english.py): onnx-asr Parakeet v2 int8 files.
ENGLISH_PREFIX = CFG.get("english_prefix", "")
#: English text to speech (english_tts.py): Kokoro-82M ONNX files.
KOKORO_PREFIX = CFG.get("kokoro_prefix", "")
#: Speech languages beside Amharic: a list of {"code", "prefix", "name"}, each a
#: release folder (weights, decoder.json, lm/) at `prefix` in `bucket`. Pinned
#: here like the Amharic prefix, so every machine in the group serves the same.
LANG_SPECS = ";".join(f"{x['code']}={x['prefix']}|{x.get('name', x['code'])}"
                      for x in CFG.get("languages", []))
SECRET_PARAM = CFG.get("secret_param", "/hohe/asr-secret")
NAME = CFG.get("name", "hohe-asr")
PORT = int(CFG.get("port", 8080))
#: Ordered by preference. Several families and sizes so the spot pool is deep
#: enough that we are rarely without capacity; capacity-optimized picks whichever
#: is least likely to be interrupted right now.
#: 16 GB, not 8: ASR plus translation plus the romanized converter sit near
#: 6.7 GB at rest, and the 8 GB c7i was OOM-killed twice on 28 Nov 2026.
#:
#: In priority order (capacity-optimized-prioritized), measured 11 Dec 2026 in
#: BENCH.md: AMD Zen 4/5 parts have four real cores at xlarge where the m6a and
#: Intel parts have two cores with SMT, and the m8a did a 178 s clip in 11.5 s
#: against 57 s on the m6a, for about the same spot price. The older types stay
#: at the end only so the group is never without capacity. m7i before m6a: a 10 s clip
#: takes 1.6 s there against 3.2 s (25 Dec 2026: a spot replacement on 15 Dec had landed
#: on m6a and app dictation waited 1.5 to 7 s for the recogniser; refreshed onto m8a).
TYPES = ["m8a.xlarge", "m7a.xlarge", "m7i.xlarge", "m6a.xlarge", "m6i.xlarge"]
#: One machine is the resting state and what the bot needs. The ceiling exists
#: for the public demo: a link that does well puts a crowd behind a service that
#: takes one clip at a time, and the failure is not abuse, it is being slow in
#: front of the largest audience we will get. Five machines is about $11 for a
#: busy day and they go away again on their own.
MAX_MACHINES = 5
#: Each machine works one clip at a time, so busy really does mean busy. 55%
#: average adds a machine while people are still being answered quickly rather
#: than after they have given up.
TARGET_CPU = 55.0
THREADS = 4  # measured: eight is no faster and slower on short clips, see BENCH.md

#: The GPU machine, approved 11 Dec 2026: one spot T4 as the primary for Amharic
#: transcription, with the CPU group above as the always-on backup. Its own
#: group (min 1, max 1), launch template and target group, reached through a
#: second listener on the same internal load balancer, so the CPU address the
#: bot and the subtitle tool use does not change. The API tries this first and
#: retries once on the CPU group (apps/api/src/upstream/hohe-serve.ts).
#:
#: Spot only. g4dn.xlarge first; g5.xlarge and g6.xlarge are there for when the
#: T4 pool is empty (it was, in every zone, on the day this was written), at
#: roughly 1.5x to 2x the price. On-demand is NOT automatic: while no GPU spot is
#: to be had the CPU group serves everything, and switching to on-demand
#: (about $480 a month for g4dn) is a decision, set "gpu_on_demand": true.
GPU = CFG.get("gpu", {})
GPU_NAME = f"{NAME}-gpu"
GPU_PORT = int(GPU.get("port", 8081))
GPU_TYPES = GPU.get("types", ["g4dn.xlarge", "g5.xlarge", "g6.xlarge"])
GPU_BATCH_MAX = int(GPU.get("batch_max", 8))
GPU_ON_DEMAND = bool(GPU.get("on_demand", False))


def aws(*a: str, check: bool = True) -> str:
    p = subprocess.run(["aws", "--profile", PROFILE, "--region", REGION, *a], capture_output=True, text=True)
    if check and p.returncode:
        sys.exit(f"aws {' '.join(a[:3])}: {p.stderr.strip()}")
    return p.stdout.strip()


def j(*a: str, check: bool = True):
    out = aws(*a, "--output", "json", check=check)
    return json.loads(out) if out else None


def ami() -> str:
    return aws("ssm", "get-parameter", "--name",
               "/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64",
               "--query", "Parameter.Value", "--output", "text")


def sg(name: str, desc: str) -> str:
    got = j("ec2", "describe-security-groups", "--filters", f"Name=group-name,Values={name}",
            f"Name=vpc-id,Values={VPC}", check=False)
    if got and got["SecurityGroups"]:
        return got["SecurityGroups"][0]["GroupId"]
    return aws("ec2", "create-security-group", "--group-name", name, "--description", desc,
               "--vpc-id", VPC, "--query", "GroupId", "--output", "text")


def allow(group: str, source: str) -> None:
    aws("ec2", "authorize-security-group-ingress", "--group-id", group, "--protocol", "tcp",
        "--port", str(PORT), "--source-group", source, check=False)


def secret() -> str:
    got = aws("ssm", "get-parameter", "--name", SECRET_PARAM, "--with-decryption",
              "--query", "Parameter.Value", "--output", "text", check=False)
    if got:
        return got
    value = secrets.token_urlsafe(32)
    aws("ssm", "put-parameter", "--name", SECRET_PARAM, "--type", "SecureString", "--value", value)
    print(f"made a new shared secret at {SECRET_PARAM}; set ASR_SECRET on the bot from there")
    return value


def resolve_model() -> tuple[str, str, str]:
    """Which bucket and prefix this deploy will bake in, and a line to print.

    Returns (bucket, prefix, description). Exits rather than guessing: a deploy
    that silently fell back to a stale prefix because a channel file was
    unreadable is how the wrong model ends up in production.
    """
    if CHANNEL:
        if not (MODEL_BUCKET and MODEL):
            sys.exit("config has `channel` but not `model_bucket` and `model`")
        key = f"{MODEL}/channels/{CHANNEL}"
        r = subprocess.run(
            ["aws", "s3", "cp", f"s3://{MODEL_BUCKET}/{key}", "-",
             "--region", REGION, "--profile", PROFILE],
            capture_output=True, text=True,
        )
        if r.returncode != 0:
            sys.exit(f"cannot read s3://{MODEL_BUCKET}/{key}\n{r.stderr.strip()}\n"
                     f"set it with: python ../../ml/common/models-bucket/channel.py set {MODEL} {CHANNEL} <version>")
        version = r.stdout.strip()
        if not version:
            sys.exit(f"s3://{MODEL_BUCKET}/{key} is empty; nothing is on the {CHANNEL} channel")
        prefix = f"{MODEL}/{version}"
        return MODEL_BUCKET, prefix, f"{MODEL} {version} (channel {CHANNEL})"

    if not MODEL_PREFIX:
        sys.exit("config needs either `channel` or `model_prefix`")
    return BUCKET, MODEL_PREFIX, f"{MODEL_PREFIX} (literal prefix, not a channel)"


def user_data() -> str:
    model_bucket, model_prefix, described = resolve_model()
    # Printed on every deploy on purpose: the one thing worth being certain of
    # afterwards is which weights went out.
    print(f"model: {described}")
    print(f"       s3://{model_bucket}/{model_prefix}/")
    for x in CFG.get("languages", []):
        print(f"  + {x['code']}: s3://{BUCKET}/{x['prefix']}/ ({x.get('name', x['code'])})")
    t = (HERE / "user_data.sh").read_text()
    for k, v in {"@@BUCKET@@": BUCKET, "@@MODEL_BUCKET@@": model_bucket,
                 "@@MODEL_PREFIX@@": model_prefix, "@@CODE_KEY@@": CODE_KEY,
                 "@@SECRET_PARAM@@": SECRET_PARAM, "@@THREADS@@": str(THREADS),
                 "@@TRANSLATE_PREFIX@@": TRANSLATE_PREFIX, "@@TRANSLATE_DEVICE@@": TRANSLATE_DEVICE,
                 "@@TRANSLATE_COMPUTE_TYPE@@": TRANSLATE_COMPUTE_TYPE,
                 "@@TRANSLATE_NAME@@": TRANSLATE_NAME,
                 "@@TRANSLIT_PREFIX@@": TRANSLIT_PREFIX, "@@TRANSLIT_NAME@@": TRANSLIT_NAME,
                 "@@ENGLISH_PREFIX@@": ENGLISH_PREFIX, "@@KOKORO_PREFIX@@": KOKORO_PREFIX,
                 "@@LANG_SPECS@@": LANG_SPECS}.items():
        t = t.replace(k, v)
    assert "@@" not in t, "unfilled placeholder in user_data.sh"
    return base64.b64encode(t.encode()).decode()


def dlami() -> str:
    """The newest AWS Deep Learning AMI with PyTorch on Amazon Linux 2023."""
    got = j("ec2", "describe-images", "--owners", "amazon", "--filters",
            "Name=name,Values=Deep Learning OSS Nvidia Driver AMI GPU PyTorch*Amazon Linux 2023*",
            "Name=state,Values=available")
    import re

    def version(i: dict) -> tuple:
        m = re.search(r"PyTorch (\d+)\.(\d+)", i["Name"])
        return (i["CreationDate"][:10], tuple(int(x) for x in m.groups()) if m else (0, 0))
    # Newest build date, then the highest PyTorch on that date (several ship
    # together; 2.13 was the one benchmarked on 11 Dec 2026).
    imgs = sorted(got["Images"], key=version)
    if not imgs:
        sys.exit("no Deep Learning AMI found")
    print(f"gpu ami: {imgs[-1]['Name']}")
    return imgs[-1]["ImageId"]


def gpu_user_data() -> str:
    model_bucket, model_prefix, described = resolve_model()
    print(f"model: {described}")
    t = (HERE / "user_data_gpu.sh").read_text()
    for k, v in {"@@BUCKET@@": BUCKET, "@@MODEL_BUCKET@@": model_bucket, "@@MODEL_PREFIX@@": model_prefix,
                 "@@CODE_KEY@@": CODE_KEY, "@@SECRET_PARAM@@": SECRET_PARAM,
                 "@@BATCH_MAX@@": str(GPU_BATCH_MAX)}.items():
        t = t.replace(k, v)
    assert "@@" not in t, "unfilled placeholder in user_data_gpu.sh"
    return base64.b64encode(t.encode()).decode()


def gpu_up() -> None:
    """Run --up first: this reuses its code upload, security groups and balancer."""
    alb_sg = sg(f"{NAME}-alb", "Hohe ASR load balancer")
    inst_sg = sg(f"{NAME}-inst", "Hohe ASR machines")
    aws("ec2", "authorize-security-group-ingress", "--group-id", alb_sg, "--protocol", "tcp",
        "--port", str(GPU_PORT), "--source-group", CLIENT_SG, check=False)

    data = {"ImageId": dlami(), "IamInstanceProfile": {"Name": PROFILE_NAME},
            "SecurityGroupIds": [inst_sg], "UserData": gpu_user_data(),
            # The AMI's root volume is large already; the weights are 2.4 GB.
            "BlockDeviceMappings": [{"DeviceName": "/dev/xvda",
                                     "Ebs": {"VolumeSize": 120, "VolumeType": "gp3", "DeleteOnTermination": True}}],
            "TagSpecifications": [{"ResourceType": "instance", "Tags": [
                {"Key": "Name", "Value": GPU_NAME}, {"Key": "Protected", "Value": "true"}]}],
            "MetadataOptions": {"HttpTokens": "required"}}
    lt = j("ec2", "describe-launch-templates", "--filters", f"Name=launch-template-name,Values={GPU_NAME}", check=False)
    if lt and lt["LaunchTemplates"]:
        aws("ec2", "create-launch-template-version", "--launch-template-name", GPU_NAME,
            "--source-version", "$Latest", "--launch-template-data", json.dumps(data))
    else:
        aws("ec2", "create-launch-template", "--launch-template-name", GPU_NAME,
            "--launch-template-data", json.dumps(data))

    tg = j("elbv2", "describe-target-groups", "--names", GPU_NAME, check=False)
    if tg and tg["TargetGroups"]:
        tg_arn = tg["TargetGroups"][0]["TargetGroupArn"]
    else:
        tg_arn = j("elbv2", "create-target-group", "--name", GPU_NAME, "--protocol", "HTTP", "--port", str(PORT),
                   "--vpc-id", VPC, "--target-type", "instance", "--health-check-path", "/health",
                   # Quick to notice a dead machine: the API only falls back
                   # once the balancer says there is nobody to send to.
                   "--health-check-interval-seconds", "10", "--healthy-threshold-count", "2",
                   "--unhealthy-threshold-count", "2",
                   )["TargetGroups"][0]["TargetGroupArn"]
        # A spot machine leaving should not hold requests for the default 300 s.
        aws("elbv2", "modify-target-group-attributes", "--target-group-arn", tg_arn,
            "--attributes", "Key=deregistration_delay.timeout_seconds,Value=30")

    lb = j("elbv2", "describe-load-balancers", "--names", NAME)["LoadBalancers"][0]
    listeners = j("elbv2", "describe-listeners", "--load-balancer-arn", lb["LoadBalancerArn"])["Listeners"]
    if not any(x["Port"] == GPU_PORT for x in listeners):
        aws("elbv2", "create-listener", "--load-balancer-arn", lb["LoadBalancerArn"], "--protocol", "HTTP",
            "--port", str(GPU_PORT), "--default-actions", f"Type=forward,TargetGroupArn={tg_arn}")

    od = 100 if GPU_ON_DEMAND else 0
    policy = {"LaunchTemplate": {
        "LaunchTemplateSpecification": {"LaunchTemplateName": GPU_NAME, "Version": "$Latest"},
        "Overrides": [{"InstanceType": t} for t in GPU_TYPES]},
        "InstancesDistribution": {"OnDemandBaseCapacity": 0, "OnDemandPercentageAboveBaseCapacity": od,
                                  "OnDemandAllocationStrategy": "prioritized",
                                  "SpotAllocationStrategy": "capacity-optimized-prioritized"}}
    asg = j("autoscaling", "describe-auto-scaling-groups", "--auto-scaling-group-names", GPU_NAME, check=False)
    common = ["--mixed-instances-policy", json.dumps(policy), "--min-size", "1", "--max-size", "1",
              "--desired-capacity", "1", "--capacity-rebalance", "--health-check-grace-period", "900"]
    if asg and asg["AutoScalingGroups"]:
        aws("autoscaling", "update-auto-scaling-group", "--auto-scaling-group-name", GPU_NAME, *common)
    else:
        aws("autoscaling", "create-auto-scaling-group", "--auto-scaling-group-name", GPU_NAME, *common,
            "--vpc-zone-identifier", ",".join(SUBNETS), "--target-group-arns", tg_arn,
            "--health-check-type", "ELB", "--tags", f"Key=Name,Value={GPU_NAME},PropagateAtLaunch=true")
    print(f"\nHOHE_SERVE_GPU_URL=http://{lb['DNSName']}:{GPU_PORT}")
    print(f"types {', '.join(GPU_TYPES)}; {'on-demand' if GPU_ON_DEMAND else 'spot only'}; min 1 max 1")


def up() -> None:
    # The code the machine runs travels through S3, like the weights, so a
    # replacement always starts from exactly what was last deployed.
    aws("s3", "cp", str(HERE.parent / "serve.py"), f"s3://{BUCKET}/{CODE_KEY}")
    # serve.py imports mtfix.py (translation pre and post steps), kept beside it.
    aws("s3", "cp", str(HERE.parent / "mtfix.py"), f"s3://{BUCKET}/{CODE_KEY.rsplit('/', 1)[0]}/mtfix.py")
    # sensitive.py decides the "check with a person" flag in /translate responses.
    aws("s3", "cp", str(HERE.parent / "sensitive.py"), f"s3://{BUCKET}/{CODE_KEY.rsplit('/', 1)[0]}/sensitive.py")
    # romanized.py reads Amharic typed in Latin letters into Fidel; its English word list beside it.
    # lexicon.py: exact proverb and greeting lookups (data sits in the model folder).
    # langs.py: speech languages beside Amharic (config `languages`).
    for f in ("romanized.py", "romanized_en.txt", "lexicon.py", "langs.py", "english.py", "english_tts.py"):
        aws("s3", "cp", str(HERE.parent / f), f"s3://{BUCKET}/{CODE_KEY.rsplit('/', 1)[0]}/{f}")
    # decoders/<code>.json: serving overrides for a language's decoder.json (see langs.py).
    for f in sorted((HERE.parent / "decoders").glob("*.json")):
        aws("s3", "cp", str(f), f"s3://{BUCKET}/{CODE_KEY.rsplit('/', 1)[0]}/decoders/{f.name}")
    secret()

    alb_sg = sg(f"{NAME}-alb", "Hohe ASR load balancer")
    inst_sg = sg(f"{NAME}-inst", "Hohe ASR machines")
    allow(alb_sg, CLIENT_SG)     # only the bot's server may reach the balancer
    allow(inst_sg, alb_sg)       # only the balancer may reach the machines

    lt = j("ec2", "describe-launch-templates", "--filters", f"Name=launch-template-name,Values={NAME}", check=False)
    data = {"ImageId": ami(), "IamInstanceProfile": {"Name": PROFILE_NAME},
            "SecurityGroupIds": [inst_sg], "UserData": user_data(),
            "BlockDeviceMappings": [{"DeviceName": "/dev/xvda",
                                     "Ebs": {"VolumeSize": 30, "VolumeType": "gp3", "DeleteOnTermination": True}}],
            # Protected=true, because the reaper kills anything whose CPU has been
            # quiet for half an hour, and a transcription service is quiet by
            # design: it does nothing at all between voice notes. Without this
            # tag the reaper and the scaling group fight forever, the reaper
            # terminating an idle machine and the group booting another, and
            # every round costs five minutes of the service being down.
            "TagSpecifications": [{"ResourceType": "instance", "Tags": [
                {"Key": "Name", "Value": NAME}, {"Key": "Protected", "Value": "true"}]}],
            "MetadataOptions": {"HttpTokens": "required"}}
    if lt and lt["LaunchTemplates"]:
        aws("ec2", "create-launch-template-version", "--launch-template-name", NAME,
            "--source-version", "$Latest", "--launch-template-data", json.dumps(data))
    else:
        aws("ec2", "create-launch-template", "--launch-template-name", NAME,
            "--launch-template-data", json.dumps(data))

    tg = j("elbv2", "describe-target-groups", "--names", NAME, check=False)
    if tg and tg["TargetGroups"]:
        tg_arn = tg["TargetGroups"][0]["TargetGroupArn"]
    else:
        tg_arn = j("elbv2", "create-target-group", "--name", NAME, "--protocol", "HTTP", "--port", str(PORT),
                   "--vpc-id", VPC, "--target-type", "instance", "--health-check-path", "/health",
                   # Loading 2.4 GB takes a minute or two, so the grace is wide.
                   "--health-check-interval-seconds", "15", "--healthy-threshold-count", "2",
                   "--unhealthy-threshold-count", "4",
                   )["TargetGroups"][0]["TargetGroupArn"]

    lb = j("elbv2", "describe-load-balancers", "--names", NAME, check=False)
    if lb and lb["LoadBalancers"]:
        lb_arn, dns = lb["LoadBalancers"][0]["LoadBalancerArn"], lb["LoadBalancers"][0]["DNSName"]
    else:
        made = j("elbv2", "create-load-balancer", "--name", NAME, "--type", "application",
                 "--scheme", "internal", "--security-groups", alb_sg, "--subnets", *SUBNETS)["LoadBalancers"][0]
        lb_arn, dns = made["LoadBalancerArn"], made["DNSName"]
        aws("elbv2", "create-listener", "--load-balancer-arn", lb_arn, "--protocol", "HTTP",
            "--port", str(PORT), "--default-actions", f"Type=forward,TargetGroupArn={tg_arn}")

    asg = j("autoscaling", "describe-auto-scaling-groups", "--auto-scaling-group-names", NAME, check=False)
    policy = {"LaunchTemplate": {
        "LaunchTemplateSpecification": {"LaunchTemplateName": NAME, "Version": "$Latest"},
        "Overrides": [{"InstanceType": t} for t in TYPES]},
        # Entirely spot. capacity-optimized picks the deepest pool, which is the
        # single biggest lever on how often we are interrupted.
        # Prioritized: TYPES is in measured order of speed, and AWS still
        # skips a type whose pool is short, so the order costs no capacity.
        "InstancesDistribution": {"OnDemandBaseCapacity": 0, "OnDemandPercentageAboveBaseCapacity": 0,
                                  "SpotAllocationStrategy": "capacity-optimized-prioritized"}}
    if asg and asg["AutoScalingGroups"]:
        aws("autoscaling", "update-auto-scaling-group", "--auto-scaling-group-name", NAME,
            "--mixed-instances-policy", json.dumps(policy), "--min-size", "1",
            "--max-size", str(MAX_MACHINES), "--health-check-grace-period", "900")
    else:
        aws("autoscaling", "create-auto-scaling-group", "--auto-scaling-group-name", NAME,
            "--mixed-instances-policy", json.dumps(policy), "--min-size", "1",
            "--max-size", str(MAX_MACHINES),
            "--desired-capacity", "1", "--vpc-zone-identifier", ",".join(SUBNETS),
            "--target-group-arns", tg_arn, "--health-check-type", "ELB",
            # Long enough for a boot that installs torch, copies the weights of
            # every language and, on the very first boot, builds the kenlm wheel.
            "--health-check-grace-period", "900",
            "--tags", f"Key=Name,Value={NAME},PropagateAtLaunch=true")
    # Target tracking rather than step scaling: one rule, no alarms to keep in
    # sync, and AWS handles the cooldowns. Scaling in is slow on purpose, so a
    # lull between two waves of visitors does not throw away a warm machine
    # that takes five minutes to replace.
    aws("autoscaling", "put-scaling-policy", "--auto-scaling-group-name", NAME,
        "--policy-name", f"{NAME}-cpu", "--policy-type", "TargetTrackingScaling",
        "--estimated-instance-warmup", "420",
        "--target-tracking-configuration", json.dumps({
            "PredefinedMetricSpecification": {"PredefinedMetricType": "ASGAverageCPUUtilization"},
            "TargetValue": TARGET_CPU, "DisableScaleIn": False}))

    print(f"\nASR_URL=http://{dns}:{PORT}")
    print(f"scales 1 to {MAX_MACHINES} machines at {TARGET_CPU:.0f}% average cpu")
    print(f"ASR_SECRET: read it from SSM at {SECRET_PARAM}")


def status(name: str = NAME) -> None:
    asg = j("autoscaling", "describe-auto-scaling-groups", "--auto-scaling-group-names", name, check=False)
    if not asg or not asg["AutoScalingGroups"]:
        return print("not deployed")
    g = asg["AutoScalingGroups"][0]
    for i in g["Instances"]:
        print(f"  {i['InstanceId']}  {i['InstanceType']}  {i['LifecycleState']}  health={i['HealthStatus']}")
    lb = j("elbv2", "describe-load-balancers", "--names", NAME, check=False)
    if lb and lb["LoadBalancers"]:
        print(f"  address http://{lb['LoadBalancers'][0]['DNSName']}:{PORT}")
    tg = j("elbv2", "describe-target-groups", "--names", name, check=False)
    if tg and tg["TargetGroups"]:
        h = j("elbv2", "describe-target-health", "--target-group-arn", tg["TargetGroups"][0]["TargetGroupArn"])
        for t in h["TargetHealthDescriptions"]:
            print(f"  target {t['Target']['Id']}: {t['TargetHealth']['State']} "
                  f"{t['TargetHealth'].get('Description', '')}")


def restart(name: str = NAME) -> None:
    """New code or new weights: replace the machines, which re-runs user_data.

    Launch before terminate: MinHealthyPercentage 100 with MaxHealthyPercentage
    200 makes the group start the replacement first, wait until the balancer
    calls it healthy, and only then retire the old one, so at least one machine
    answers throughout. (It used to be 0, which stops the old one first and
    takes ASR down for the boot, a few minutes.)
    """
    pref = {"MinHealthyPercentage": 100, "MaxHealthyPercentage": 200, "InstanceWarmup": 300}
    aws("autoscaling", "start-instance-refresh", "--auto-scaling-group-name", name,
        "--preferences", json.dumps(pref))
    print("replacing machines, new one first; watch with --status")


def down() -> None:
    aws("autoscaling", "delete-auto-scaling-group", "--auto-scaling-group-name", NAME, "--force-delete", check=False)
    lb = j("elbv2", "describe-load-balancers", "--names", NAME, check=False)
    if lb and lb["LoadBalancers"]:
        aws("elbv2", "delete-load-balancer", "--load-balancer-arn", lb["LoadBalancers"][0]["LoadBalancerArn"])
        time.sleep(20)
    tg = j("elbv2", "describe-target-groups", "--names", NAME, check=False)
    if tg and tg["TargetGroups"]:
        aws("elbv2", "delete-target-group", "--target-group-arn", tg["TargetGroups"][0]["TargetGroupArn"], check=False)
    aws("ec2", "delete-launch-template", "--launch-template-name", NAME, check=False)
    print("removed (security groups and the secret are left alone)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for flag in ("up", "status", "restart", "down", "gpu-up", "gpu-status", "gpu-restart"):
        ap.add_argument(f"--{flag}", action="store_true")
    a = ap.parse_args()
    if a.gpu_up:
        gpu_up()
    elif a.gpu_status:
        status(GPU_NAME)
    elif a.gpu_restart:
        restart(GPU_NAME)
    elif a.up:
        up()
    elif a.restart:
        restart()
    elif a.down:
        down()
    elif a.status:
        status()
    else:
        ap.print_help()
