#!/usr/bin/env python3
"""Does batching change the transcript? Run this before trusting a batched build.

    python batch_check.py /path/to/clips            # a directory of audio
    python batch_check.py clip1.ogg clip2.wav ...

Why this script exists rather than a unit test: a batching bug does not raise.
The pass succeeds, every caller gets a transcript, and some of them are subtly
wrong because padding leaked into the encoder. The only honest check is to
transcribe the same audio both ways and compare the strings.

It imports serve.py, so it uses exactly the model, processor and dtype the
service uses, on whatever hardware it is run on. A pass on CPU does not prove a
pass on CUDA: fp16 makes small numerical differences that can flip an argmax,
so run it on the hardware you intend to serve from.

Exit code 0 when every clip matches, 1 otherwise.
"""
from __future__ import annotations

import sys
from pathlib import Path

AUDIO_SUFFIXES = {".wav", ".ogg", ".opus", ".mp3", ".m4a", ".mp4", ".flac", ".webm"}


def collect(args: list[str]) -> list[Path]:
    paths: list[Path] = []
    for arg in args:
        p = Path(arg)
        if p.is_dir():
            paths.extend(sorted(q for q in p.iterdir() if q.suffix.lower() in AUDIO_SUFFIXES))
        elif p.is_file():
            paths.append(p)
        else:
            print(f"skipping {p}: not a file or directory")
    return paths


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2

    paths = collect(sys.argv[1:])
    if len(paths) < 2:
        print("need at least two clips: a batch of one proves nothing")
        return 2

    import serve

    serve.load()
    print(f"device={serve._device} batch_max={serve.BATCH_MAX} clips={len(paths)}")

    # Decode once, so a difference can only come from the model call and never
    # from ffmpeg being handed the same file twice.
    chunks: list = []
    labels: list[str] = []
    for p in paths:
        audio = serve.decode_audio(p.read_bytes())
        # The service never sees a whole recording, it sees cut_points pieces,
        # so compare at that granularity rather than on whole files.
        for i, (a, b) in enumerate(serve.cut_points(audio)):
            chunks.append(audio[a:b])
            labels.append(f"{p.name}#{i}")

    print(f"{len(chunks)} chunks after cutting")

    singles = [serve.run_piece(c) for c in chunks]

    # Deliberately mixed lengths in one batch. Equal-length chunks are the case
    # padding cannot get wrong, so a check built from them would pass while the
    # real traffic failed.
    order = sorted(range(len(chunks)), key=lambda i: len(chunks[i]), reverse=True)
    mixed = [chunks[i] for i in order]
    batched_out = serve.run_batch(mixed)
    batched = [""] * len(chunks)
    for slot, i in enumerate(order):
        batched[i] = batched_out[slot]

    bad = 0
    for label, one, many in zip(labels, singles, batched):
        if one != many:
            bad += 1
            print(f"\nDIFFERS {label}")
            print(f"  single : {one!r}")
            print(f"  batched: {many!r}")

    print(f"\n{len(chunks) - bad}/{len(chunks)} identical")
    if bad:
        print("batching CHANGES transcripts. Do not deploy this build.")
        return 1
    print("batching is transcript-identical on this hardware.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
