#!/usr/bin/env python3
"""Latency and throughput of /transcribe under several worker layouts, on the box.

Runs ON a hohe-asr machine (booted from the normal launch template, not in the
group), after `systemctl stop hohe`. Starts serve.py once per variant on port
8090 with ASR only (no translation, no Oromo) unless a variant asks for them,
and measures through HTTP, so ffmpeg decoding and the streaming response are
in the numbers exactly as in production.

    python bench_pieces.py --old /opt/bench/serve_old.py --new /opt/bench/serve_new.py \
        --clip180 /opt/bench/c180.opus --clip10 /opt/bench/c10.opus --out /opt/bench/result.json

Tests per variant:
    lone10     one 10 s clip at a time, 5 runs, median
    lone180    one ~180 s clip at a time, 2 runs, mean (and the transcript)
    conc4x180  four ~180 s clips at once: wall time and mean per request
    conc4x10   four 10 s clips at once
    fair       a 180 s clip, then a 10 s clip 3 s later: the 10 s one's latency
    tr_*       (full variant only) /translate alone, and beside a 180 s clip
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time
import urllib.request

PORT = 8090
URL = f"http://127.0.0.1:{PORT}"


def post_audio(path: str, lang: str | None = None) -> dict:
    t = time.monotonic()
    # Old serve.py clamps this down to its own 180; the new one needs it for >180 s.
    cmd = ["curl", "-s", "-N", "-H", "x-max-seconds: 3600", "-F", f"audio=@{path}", f"{URL}/transcribe"]
    if lang:
        cmd[3:3] = ["-H", f"x-language: {lang}"]
    out = subprocess.run(cmd, capture_output=True, text=True).stdout
    wall = time.monotonic() - t
    lines = [json.loads(x) for x in out.splitlines() if x.strip()]
    final = lines[-1] if lines else {}
    return {"wall": round(wall, 2), "text": final.get("final"), "seconds": final.get("seconds"),
            "error": None if "final" in final else out[:200]}


def post_translate(text: str) -> float:
    t = time.monotonic()
    req = urllib.request.Request(f"{URL}/translate", data=json.dumps({"text": text, "direction": "am->en"}).encode(),
                                 headers={"content-type": "application/json"})
    urllib.request.urlopen(req, timeout=120).read()
    return time.monotonic() - t


def parallel(fns) -> list:
    out = [None] * len(fns)

    def run(i, f):
        out[i] = f()
    ts = [threading.Thread(target=run, args=(i, f)) for i, f in enumerate(fns)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return out


def start(script: str, env: dict) -> subprocess.Popen:
    e = {k: v for k, v in os.environ.items()}
    for k in ("TRANSLATE_DIR", "TRANSLIT_DIR", "LANG_MODELS", "ASR_SECRET"):
        e.pop(k, None)
    e.update({"MODEL_DIR": "/model", "PORT": str(PORT)})
    e.update(env)
    p = subprocess.Popen(["/opt/hohe/bin/python", script], cwd="/opt/hohe/app", env=e,
                         stdout=open(f"/opt/bench/{os.path.basename(script)}.log", "a"), stderr=subprocess.STDOUT)
    for _ in range(600):
        time.sleep(1)
        try:
            h = json.loads(urllib.request.urlopen(f"{URL}/health", timeout=2).read())
            # Wait for the optional models too when they were asked for.
            if env.get("TRANSLATE_DIR") and not h.get("romanized"):
                continue
            if env.get("LANG_MODELS") and "orm" not in (h.get("languages") or {}):
                continue
            return p
        except Exception:  # noqa: BLE001
            if p.poll() is not None:
                raise SystemExit(f"{script} died; see log")
    raise SystemExit("never healthy")


def stop(p: subprocess.Popen) -> None:
    p.terminate()
    try:
        p.wait(30)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
    time.sleep(3)


def cpu_idle_check(seconds: int = 10) -> float:
    """CPU percent the serve process uses while nothing is asked of it."""
    out = subprocess.run(["bash", "-c", f"pid=$(pgrep -f 'serve_.*py' | head -1); "
                          f"a=$(awk '{{print $14+$15}}' /proc/$pid/stat); sleep {seconds}; "
                          f"b=$(awk '{{print $14+$15}}' /proc/$pid/stat); echo $((b-a))"],
                         capture_output=True, text=True).stdout.strip()
    return round(int(out or 0) / os.sysconf("SC_CLK_TCK") / seconds * 100, 1)


def measure(a, full: bool = False, om: bool = False, old: bool = False) -> dict:
    r: dict = {}
    post_audio(a.clip10)  # warm-up
    r["lone10"] = statistics.median(post_audio(a.clip10)["wall"] for _ in range(5))
    runs = [post_audio(a.clip180) for _ in range(2)]
    r["lone180"] = round(statistics.mean(x["wall"] for x in runs), 2)
    r["audio180"] = runs[0]["seconds"]
    r["text180"] = runs[0]["text"]
    r["errors"] = [x["error"] for x in runs if x["error"]]
    t = time.monotonic()
    res = parallel([lambda: post_audio(a.clip180)] * 4)
    r["conc4x180_wall"] = round(time.monotonic() - t, 2)
    r["conc4x180_mean"] = round(statistics.mean(x["wall"] for x in res), 2)
    res = parallel([lambda: post_audio(a.clip10)] * 4)
    r["conc4x10_mean"] = round(statistics.mean(x["wall"] for x in res), 2)

    box: dict = {}

    def short_late():
        time.sleep(3)
        box["short"] = post_audio(a.clip10)["wall"]
    res = parallel([lambda: post_audio(a.clip180), short_late])
    r["fair_long"] = res[0]["wall"]
    r["fair_short"] = box["short"]
    r["idle_cpu_pct"] = cpu_idle_check()
    if a.clip600 and not old:
        x = post_audio(a.clip600)
        r["lone600"], r["audio600"], r["err600"] = x["wall"], x["seconds"], x["error"]
    if om:
        r["om60"] = round(statistics.mean(post_audio(a.clip60, "om")["wall"] for _ in range(2)), 2)
    if full:
        text = ("ዛሬ ጠዋት ወደ ገበያ ሄጄ አትክልትና ፍራፍሬ ገዛሁ። ከዚያ በኋላ ከጓደኛዬ ጋር ቡና ጠጣን። "
                "ነገ ደግሞ ወደ ቢሮ ሄጄ ስራዬን እጨርሳለሁ።")
        post_translate(text)
        r["tr_alone"] = round(statistics.median(post_translate(text) for _ in range(5)), 2)
        r["idle_cpu_pct_after_translate"] = cpu_idle_check()
        lat: list[float] = []
        done = threading.Event()

        def translator():
            while not done.is_set():
                lat.append(post_translate(text))

        th = threading.Thread(target=translator)
        th.start()
        x = post_audio(a.clip180)
        done.set()
        th.join()
        r["lone180_with_translate"] = x["wall"]
        r["tr_during_180"] = round(statistics.median(lat), 2) if lat else None
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--clip180", required=True)
    ap.add_argument("--clip10", required=True)
    ap.add_argument("--clip60", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--clip600", default="")
    ap.add_argument("--gpu", action="store_true")
    a = ap.parse_args()
    cores = os.cpu_count() or 1
    full_env = json.loads(open("/opt/bench/full_env.json").read()) if os.path.exists("/opt/bench/full_env.json") else {}
    variants = [
        ("old_2slots", a.old, {"CONCURRENCY": "2"}, False, True),
        ("new_t2", a.new, {"TORCH_THREADS": "2"}, False, True),
        ("new_t1", a.new, {"TORCH_THREADS": "1"}, False, False),
        ("new_batch4", a.new, {"TORCH_THREADS": str(cores), "BATCH_MAX": "4", "BATCH_WAIT_MS": "15"}, False, False),
    ]
    if cores >= 8:
        variants.append(("new_t4", a.new, {"TORCH_THREADS": "4"}, False, False))
    variants.append(("new_t2_full", a.new, {"TORCH_THREADS": "2", **full_env}, True, False))
    variants.append(("old_full", a.old, {"CONCURRENCY": "2", **full_env}, True, False))
    if a.gpu:
        # serve.py's CUDA defaults: fp16, batcher on (BATCH_MAX 8), 32 clip slots.
        variants = [("gpu_old", a.old, {}, False, False),
                    ("gpu_new_b8", a.new, {}, False, False),
                    ("gpu_new_b16", a.new, {"BATCH_MAX": "16"}, False, False)]
    if a.only:
        variants = [v for v in variants if v[0] in a.only.split(",")]
    results = json.load(open(a.out)) if os.path.exists(a.out) else {}
    results["cores"] = cores
    for name, script, env, full, om in variants:
        if om and not a.clip60:
            om = False
        if om:
            env = {**env, "LANG_MODELS": full_env["LANG_MODELS"]}
        print(f"== {name}", flush=True)
        p = start(script, env)
        try:
            results[name] = measure(a, full=full, om=om, old=script == a.old)
        except Exception as exc:  # noqa: BLE001
            results[name] = {"error": repr(exc)}
        finally:
            stop(p)
        print(json.dumps({k: v for k, v in results[name].items() if k != "text180"}), flush=True)
        json.dump(results, open(a.out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    sys.exit(main())
