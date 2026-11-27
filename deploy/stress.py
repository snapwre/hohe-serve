#!/usr/bin/env python3
"""How does the hosted service behave under load, and where does it stop coping?

Runs on a box inside the network, because the load balancer is internal.

    python stress.py --url http://internal-...:8080 --minutes 25

What it measures, and why each one is worth measuring.

**Latency at a given concurrency.** Each machine transcribes one clip at a
time on purpose, so the second person to arrive waits for the first. That is
the right design for a small service and the wrong one to be surprised by, so
the ramp shows exactly where the wait becomes rude.

**Time to first words.** The service streams: partial transcripts arrive while
it is still working. For somebody watching a screen this matters more than the
total, because it is the moment the page stops looking broken.

**Audio seconds per wall second.** The honest throughput number. It says how
many minutes of recording the fleet can absorb per minute of the day, which is
what decides whether a thousand voice notes an hour is fine or hopeless.

**When the machines multiply.** The group scales at 55% average processor use
and a new machine takes about five minutes to boot. The ramp is long enough to
catch that happening, and to show what the queue looks like while it does.
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

#: Concurrency steps. Past 16 the queue is the whole story, so the ramp stops
#: where the answer stops changing.
STAGES = [1, 2, 4, 8, 16, 24]


def log(m: str) -> None:
    print(f"{time.strftime('%H:%M:%S')}  {m}", flush=True)


def machines(name: str, region: str) -> int:
    """How many machines are in service right now, straight from the group."""
    try:
        out = subprocess.run(
            ["aws", "--region", region, "autoscaling", "describe-auto-scaling-groups",
             "--auto-scaling-group-names", name,
             "--query", "AutoScalingGroups[0].Instances[?LifecycleState==`InService`] | length(@)",
             "--output", "text"], capture_output=True, text=True, timeout=20)
        return int(out.stdout.strip() or 0)
    except Exception:  # noqa: BLE001
        return -1


def one_call(url: str, secret: str, clip: bytes, name: str) -> dict:
    """One transcription, timed at both the first words and the last."""
    start = time.monotonic()
    first = None
    words = 0
    try:
        with requests.post(f"{url}/transcribe", files={"audio": (name, clip)},
                           headers={"x-asr-secret": secret} if secret else {},
                           stream=True, timeout=300) as r:
            if r.status_code != 200:
                return {"ok": False, "status": r.status_code, "total": time.monotonic() - start}
            for line in r.iter_lines():
                if not line:
                    continue
                if first is None:
                    first = time.monotonic() - start
                try:
                    part = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if part.get("final") is not None:
                    words = len(str(part["final"]).split())
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "status": type(exc).__name__, "total": time.monotonic() - start}
    return {"ok": True, "first": first, "total": time.monotonic() - start, "words": words}


def pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * p))]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--secret", default="")
    ap.add_argument("--clips", type=Path, default=Path("/opt/clips"))
    ap.add_argument("--minutes", type=float, default=25)
    ap.add_argument("--asg", default="hohe-asr")
    ap.add_argument("--region", default="eu-central-1")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    clips = [(p.name, p.read_bytes()) for p in sorted(args.clips.glob("*.opus"))]
    if not clips:
        sys.exit(f"no clips in {args.clips}")
    seconds_of = {}
    for name, _ in clips:
        # The length is in the filename, written by whoever prepared them.
        try:
            seconds_of[name] = float(name.rsplit("-", 1)[1].removesuffix("s.opus"))
        except Exception:  # noqa: BLE001
            seconds_of[name] = 0.0
    log(f"{len(clips)} clips, {sum(seconds_of.values()):.0f}s of audio in the deck")

    per_stage = max(60.0, (args.minutes * 60) / len(STAGES))
    report = {"url": args.url, "stages": [], "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    picked = threading.Lock()
    cursor = [0]

    def next_clip():
        with picked:
            name, body = clips[cursor[0] % len(clips)]
            cursor[0] += 1
            return name, body

    for concurrency in STAGES:
        log(f"== {concurrency} at once, for {per_stage:.0f}s")
        stop_at = time.monotonic() + per_stage
        results: list[dict] = []
        machines_seen: list[int] = []

        def worker() -> None:
            while time.monotonic() < stop_at:
                name, body = next_clip()
                r = one_call(args.url, args.secret, body, name)
                r["clip"] = name
                r["audio_s"] = seconds_of.get(name, 0.0)
                results.append(r)

        watcher_stop = threading.Event()

        def watch() -> None:
            while not watcher_stop.is_set():
                machines_seen.append(machines(args.asg, args.region))
                watcher_stop.wait(30)

        w = threading.Thread(target=watch, daemon=True)
        w.start()
        began = time.monotonic()
        with ThreadPoolExecutor(concurrency) as pool:
            for _ in range(concurrency):
                pool.submit(worker)
        elapsed = time.monotonic() - began
        watcher_stop.set()

        good = [r for r in results if r["ok"]]
        totals = [r["total"] for r in good]
        firsts = [r["first"] for r in good if r.get("first") is not None]
        audio = sum(r["audio_s"] for r in good)
        stage = {
            "concurrency": concurrency,
            "seconds": round(elapsed, 1),
            "clips": len(results),
            "failed": len(results) - len(good),
            "errors": sorted({str(r.get("status")) for r in results if not r["ok"]}),
            "latency_p50": round(pct(totals, 0.5), 2),
            "latency_p95": round(pct(totals, 0.95), 2),
            "latency_worst": round(max(totals), 2) if totals else 0,
            "first_words_p50": round(pct(firsts, 0.5), 2),
            "audio_per_wall_second": round(audio / elapsed, 2) if elapsed else 0,
            "clips_per_minute": round(len(good) / elapsed * 60, 1) if elapsed else 0,
            "machines": sorted(set(machines_seen)),
        }
        report["stages"].append(stage)
        log(f"   {json.dumps(stage)}")
        # A breath between stages, so one stage's queue is not the next one's
        # starting condition.
        time.sleep(20)

    report["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print(json.dumps(report, indent=1), flush=True)
    if args.out:
        import boto3
        b, k = args.out.removeprefix("s3://").split("/", 1)
        boto3.client("s3", region_name=args.region).put_object(
            Bucket=b, Key=k, Body=json.dumps(report, indent=1).encode())
        log(f"written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
