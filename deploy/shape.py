#!/usr/bin/env python3
"""How many workers should one machine run, and how many threads each?

Runs on a box on its own, against a local copy of the service, so production is
not the laboratory.

Today one worker is given every core and serves one request at a time. The
alternative is several workers with a core each, which serves several people at
once but gives each of them a slower machine. Which is better is an arithmetic
question with a measurable answer, and the answer decides what a machine costs
per simultaneous user.

Three shapes on the same hardware, the same clips and the same load:

    1 worker  x 4 threads   today
    2 workers x 2 threads
    4 workers x 1 thread

For each: how much audio per second the machine absorbs, what each person
waits, and how much memory it takes, because every worker loads its own copy of
the weights and a machine with 8 GB may simply not have room for four.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

SHAPES = [(1, 4), (2, 2), (4, 1)]
CONCURRENCY = [1, 4, 8]


def log(m: str) -> None:
    print(f"{time.strftime('%H:%M:%S')}  {m}", flush=True)


def memory_mb(parent: int) -> float:
    """Resident memory of the server and its workers, from the kernel.

    The first version matched process arguments, which uvicorn's workers do not
    carry, so it reported 22 MB for a 2.4 GB model and I nearly believed it.
    """
    def rss(pid: int) -> int:
        try:
            for line in Path(f"/proc/{pid}/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
        except OSError:
            return 0
        return 0

    def children(pid: int) -> list[int]:
        try:
            return [int(x) for x in
                    Path(f"/proc/{pid}/task/{pid}/children").read_text().split()]
        except OSError:
            return []

    seen, stack, total = set(), [parent], 0
    while stack:
        pid = stack.pop()
        if pid in seen:
            continue
        seen.add(pid)
        total += rss(pid)
        stack.extend(children(pid))
    return round(total / 1024, 1)


def start(workers: int, threads: int, port: int) -> subprocess.Popen:
    env = dict(os.environ, OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads),
               MODEL_DIR="/model", ASR_SECRET="")
    return subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "serve:app", "--host", "127.0.0.1",
         "--port", str(port), "--workers", str(workers), "--log-level", "warning"],
        cwd="/opt/app", env=env, preexec_fn=os.setsid)


def wait_ready(port: int, workers: int) -> bool:
    # Every worker has to have loaded the model, not just the first one to
    # answer, or the first clips are timed against a machine still reading
    # 2.4 GB off disk.
    deadline = time.time() + 900
    ok = 0
    while time.time() < deadline:
        try:
            if requests.get(f"http://127.0.0.1:{port}/health", timeout=5).status_code == 200:
                ok += 1
                if ok >= workers * 3:
                    return True
            else:
                ok = 0
        except requests.RequestException:
            ok = 0
        time.sleep(2)
    return False


def call(port: int, name: str, body: bytes) -> dict:
    start_t = time.monotonic()
    try:
        with requests.post(f"http://127.0.0.1:{port}/transcribe",
                           files={"audio": (name, body)}, stream=True, timeout=600) as r:
            if r.status_code != 200:
                return {"ok": False, "total": time.monotonic() - start_t}
            for _ in r.iter_lines():
                pass
    except requests.RequestException as exc:
        return {"ok": False, "total": time.monotonic() - start_t, "why": type(exc).__name__}
    return {"ok": True, "total": time.monotonic() - start_t}


def save(report: dict, out: str) -> None:
    """Write after every measurement, not once at the end.

    The first run finished, printed its table and then failed to upload it, so
    the numbers survived only in a console log that had already been truncated.
    """
    if not out:
        return
    try:
        import boto3
        b, k = out.removeprefix("s3://").split("/", 1)
        boto3.client("s3", region_name="eu-central-1").put_object(
            Bucket=b, Key=k, Body=json.dumps(report, indent=1).encode())
    except Exception as exc:  # noqa: BLE001
        log(f"could not save: {type(exc).__name__}: {exc}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=Path, default=Path("/opt/clips"))
    ap.add_argument("--seconds", type=float, default=240)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    clips = [(p.name, p.read_bytes()) for p in sorted(args.clips.glob("*.opus"))]
    if not clips:
        sys.exit("no clips")
    length = {}
    for name, _ in clips:
        try:
            length[name] = float(name.rsplit("-", 1)[1].removesuffix("s.opus"))
        except Exception:  # noqa: BLE001
            length[name] = 0.0

    report = {"shapes": [], "cores": os.cpu_count()}
    port = 8100
    for workers, threads in SHAPES:
        port += 1
        log(f"== {workers} worker(s) x {threads} thread(s)")
        proc = start(workers, threads, port)
        try:
            if not wait_ready(port, workers):
                log("   never came up; skipping")
                continue
            time.sleep(5)
            mem = memory_mb(proc.pid)
            log(f"   memory with the model loaded: {mem} MB")
            entry = {"workers": workers, "threads": threads, "memory_mb": mem, "load": []}
            report["shapes"].append(entry)
            for concurrency in CONCURRENCY:
                results: list[dict] = []
                cursor = [0]
                stop_at = time.monotonic() + args.seconds

                def worker() -> None:
                    while time.monotonic() < stop_at:
                        i = cursor[0] % len(clips)
                        cursor[0] += 1
                        name, body = clips[i]
                        r = call(port, name, body)
                        r["audio_s"] = length[name]
                        results.append(r)

                began = time.monotonic()
                with ThreadPoolExecutor(concurrency) as pool:
                    for _ in range(concurrency):
                        pool.submit(worker)
                elapsed = time.monotonic() - began
                good = [r for r in results if r["ok"]]
                totals = sorted(r["total"] for r in good)
                entry["load"].append({
                    "concurrency": concurrency,
                    "clips": len(good),
                    "failed": len(results) - len(good),
                    "median_wait": round(statistics.median(totals), 2) if totals else 0,
                    "worst_wait": round(totals[-1], 2) if totals else 0,
                    "audio_per_wall_second": round(sum(r["audio_s"] for r in good) / elapsed, 2),
                    "why_failed": sorted({r.get("why", "?") for r in results if not r["ok"]}),
                })
                save(report, args.out)
                log(f"   {json.dumps(entry['load'][-1])}")
            save(report, args.out)
        finally:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            time.sleep(8)

    print(json.dumps(report, indent=1), flush=True)
    if args.out:
        import boto3
        b, k = args.out.removeprefix("s3://").split("/", 1)
        boto3.client("s3", region_name="eu-central-1").put_object(
            Bucket=b, Key=k, Body=json.dumps(report, indent=1).encode())
        log(f"written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
