# How fast is Hohe ASR without a GPU

Measured 20 September 2026 on a c7i.2xlarge in eu-central-1, on the v0.3
weights. Real time factor is seconds of compute per second of audio, so 0.25
means a ten second clip takes two and a half seconds. Lower is better and
anything under 1.0 is faster than real time.

| Audio | 1 thread | 2 threads | 4 threads | 8 threads |
|---|---:|---:|---:|---:|
| 5 s, fp32 | 0.495 | 0.277 | 0.146 | 0.163 |
| 5 s, **int8** | 0.231 | 0.135 | **0.078** | 0.084 |
| 15 s, fp32 | 0.716 | 0.376 | 0.219 | 0.199 |
| 15 s, **int8** | 0.477 | 0.260 | **0.155** | 0.139 |
| 30 s, fp32 | 1.014 | 0.560 | 0.319 | 0.278 |
| 30 s, **int8** | 0.793 | 0.447 | **0.258** | 0.220 |

## What it decided

**No GPU.** On four ordinary cores with int8, a five second voice note is
transcribed in four tenths of a second and a thirty second one in under eight.
A GPU would cost roughly three times as much to sit idle between clicks.

**Four cores, not eight.** Eight threads is barely quicker than four and on
short clips it is slower, because the work per thread stops covering the cost
of splitting it. `c7i.xlarge` and its neighbours are the size to rent, at
around $0.09 to $0.10 an hour on spot, which is about $70 a month running
continuously, before the load balancer.

**int8 is worth having.** Between a quarter and a half of the time disappears,
for no export step and no calibration data, so the served weights cannot drift
from the evaluated ones.

**Cut long audio into pieces.** Cost grows faster than length: at four threads,
thirty seconds costs 0.258 against 0.078 for five. Attention is quadratic, so
three ten second pieces genuinely cost less than one thirty second pass. The
chunking in `serve.py` was written to make the text appear while somebody
watches, and it turns out to make the service cheaper as well.

## Reproducing it

The sweep script is `deploy/bench_userdata.sh`. One note if you run it again:
the instance profile could **read** the model bucket but not
write to it, so the box's attempt to upload its results failed silently and the
numbers above were recovered from the EC2 console log. Either read them from
the console again or add a write grant first.

## Translation loop guards (28 Nov 2026)

chrF++ on the first 200 lines of test2000, beam 4, CTranslate2 int8, c7i.xlarge.
`base` is the old setting (no guard, cap 2.5x + 20).

| setting | en->am | am->en |
|---|---|---|
| base | 65.50 | 62.96 |
| no_repeat 3 | 64.71 | 62.98 |
| no_repeat 4 | 64.87 | 63.04 |
| rep_penalty 1.1 | 65.52 | 64.05 |
| rep_penalty 1.2 | 64.36 | 63.51 |
| no_repeat 4 + rep 1.1 | 64.89 | 63.70 |
| no_repeat 4 + cap 2.0x+10 | 64.87 | 63.04 |

flores devtest (200 lines), en->am only (run cut short): base 40.40, no_repeat 3
40.15, no_repeat 4 40.23, rep 1.1 39.66, rep 1.2 38.73. am->en on flores not run.
Chosen: am->en no_repeat 4 + rep 1.1 + cap 2.0x+10 (+0.7); en->am unguarded
(any guard cost 0.2 to 0.8) with the repeat collapse in mtfix.py afterwards.

## Pieces across all cores, CPU types and a GPU (11 Dec 2026)

Through HTTP on the box (ffmpeg decode and streaming included), hohe-asr v1.0
weights, int8 on CPU and fp16 on GPU. Clips are real Amharic talking-head
TikTok audio from our harvest (opus 32 kbit/s): 178 s (six clips joined),
10 s, 600 s. Driver: `deploy/bench_pieces.py`. Seconds of wall time, lower is
better. `old` is serve.py before this change (2 slots, a clip's pieces one
after another); `new` spreads a clip's pieces over a pool of workers x 2 torch
threads. conc4 = four 178 s clips at once; fair = a 10 s clip sent 3 s after a
178 s one. Spot prices are eu-central-1 on the day; on-demand in brackets.

| box ($/h spot [OD]) | code | 10 s | 178 s | 600 s | conc4 wall / mean | fair: 10 s |
|---|---|---:|---:|---:|---:|---:|
| m6a.xlarge, 2 cores+SMT, prod ($0.098 [0.207]) | old | 3.21 | 57.1 | - | 195 / 146 | 5.6 |
| m6a.xlarge | new | 3.24 | 47.4 | - | 187 / 182 | 6.1 |
| m7i.xlarge, 2 cores+SMT ($0.104 [0.242]) | old | 1.61 | 28.9 | - | 100 / 75 | 2.7 |
| m7i.xlarge | new | 1.62 | 24.0 | - | 94 / 91 | 3.3 |
| m7a.xlarge, 4 cores Zen 4 ($0.125 [0.278]) | old | 2.15 | 39.7 | - | 85 / 62 | 2.3 |
| m7a.xlarge | new | 2.05 | 20.1 | - | 78 / 76 | 2.3 |
| **m8a.xlarge, 4 cores Zen 5 ($0.108 [0.292])** | old | 1.15 | 20.2 | - | 45 / 34 | 1.3 |
| **m8a.xlarge** | **new** | **1.12** | **11.5** | - | 45 / 44 | 2.0 |
| **m8a.xlarge** | **new, shortest-first pool (shipped)** | **1.12** | **11.7** | **41.0** | 47 / 36 | 1.6 |
| m8a.xlarge | new, 4 x 1 thread | 2.29 | 13.0 | - | 49 / 47 | 3.6 |
| m8a.xlarge | new, batch 4 x 4 threads | 0.84 | 17.0 | - | 69 / 67 | 4.6 |
| c7a.2xlarge, 8 cores ($0.203 [0.469]) | old (2 x 4) | 1.26 | 23.6 | - | 52 / 38 | 1.5 |
| c7a.2xlarge | new 4 x 2 | 2.03 | 12.4 | - | 45 / 44 | 3.4 |
| c7a.2xlarge | new 2 x 4 | 1.29 | 13.5 | - | 53 / 51 | 2.0 |
| **g4dn.xlarge, T4 ($0.33-0.36 [0.658])** | old (batcher, pieces in turn) | 0.17 | 4.9 | - | 14 / 14 | 0.16 |
| **g4dn.xlarge** | **new, batch 8** | **0.17** | **2.9** | **10.0** | 10 / 10 | 0.16 |
| g6.xlarge, L4 ($0.60-0.72 [1.006]) | new, batch 8 | 0.13 | 2.0 | 6.6 | 7 / 7 | 0.10 |
| g6.xlarge | new, batch 16 | 0.12 | 2.0 | 6.4 | 7 / 7 | 0.10 |

What it decided:

- **Pieces across workers** halves a lone long clip on any machine with four
  real cores and changes nothing for a 10 s clip (one piece). Throughput (conc4
  wall) is unchanged, as it must be: the same work, better spread. The first
  version woke waiting pieces in FIFO order, so four equal clips all finished
  together at the end (conc4 mean rose to 43.5 s) and a short clip waited behind one
  piece (fair 2.0 s). serve.py now wakes the clip with the fewest pieces left
  first (PiecePool): conc4 mean 35.7 s and fair 1.6 s, back near the old
  layout, while a lone clip keeps the full speed-up.
- **Same transcripts.** new and old give byte-identical text on the same
  hardware (m8a, 178 s clip), and batched pieces on the T4 are byte-identical
  to unbatched. Int8 on DIFFERENT CPUs is not: m6a vs m8a agree on 93% of
  characters for the 178 s clip, and m8a is the closer of the two to the fp16
  GPU (96% vs 95%). See the phone test set numbers below.
- **CPU winner: m8a.xlarge** (4 real Zen 5 cores, 16 GB) at about the m6a's
  spot price: 178 s in 11.5 s against 57 s. CPU group types are now in that
  priority order (capacity-optimized-prioritized).
- **T4: another 4x.** 178 s in 2.9 s, 10 min in 10 s, a 10 s clip in 0.17 s,
  four long clips at once in 10 s. The L4 is ~1.4x faster again for ~2x the
  price, not worth it at our load.
- **Translation beside ASR** (m8a, full config): translation alone 0.94 s;
  during a 178 s transcription 2.0 s, and the transcription 16.9 s instead of
  11.2 s. They share four cores, and the models do not use CPU while idle
  (0.0% measured).
- **Oromo** (60 s, LM decoder): m6a 31.7 s -> m8a new 7.8 s.

Accuracy on the 241 hand-corrected phone clips (`asr-eval/e23-phone`), same
weights, through /transcribe: T4 fp16 CER 0.242 / WER 0.504, m8a int8 CER
0.242 / WER 0.502, m6a int8 CER 0.243 / WER 0.507. The hardware changes single
words here and there, not the accuracy.

GPU spot capacity: on 11 Dec no g4dn.xlarge or g6.xlarge spot was available in
any eu-central-1 zone; the benchmark boxes ran on-demand. The production GPU
group is spot only and the CPU group carries all traffic whenever it is empty.

## English beside Amharic (12 Dec 2026)

Parakeet TDT 0.6B v2 int8 (onnx-asr, 2 intra-op threads, `english.py`, `POST /english`) on the
same m8a.xlarge as Amharic ASR, translation and the romanized converter. Medians of 5 to 7 runs on
the box itself (localhost, so no network). Memory: 7.3 GB used before, about 5.2 GB used plus
Parakeet's 1.3 to 1.5 GB after a fresh boot; 10 GB stays available.

| | before | after |
|---|---:|---:|
| Amharic 5 s clip | 467 ms | 458 to 464 ms |
| Amharic 12 s clip | 1,605 ms | 1,716 to 1,812 ms |
| Amharic 30 s clip | 2,428 ms | 2,586 to 2,653 ms |
| English 8 s turn | (Transcribe streaming 3 s, batch 10 s) | 242 ms |
| English 20 s turn | | 605 ms |

The "after" Amharic numbers were taken on the replacement machine, so part of the 5 to 10% on
the longer clips is the difference between two boxes (the 5 s clip is unchanged); an idle
English model uses no CPU. Worst case, English turns back to back without a pause (104 in
the run, far above real use): Amharic 5 s 604 ms, 12 s 2,046 ms, 30 s 4,806 ms. The group adds
a machine at 55% CPU. Confidence (mean token probability): English 0.91 to 0.98, Amharic heard
as English 0 to 0.62, so the interpreter's auto mode picks English at 0.8.

## Kokoro English speech beside it (12 Dec 2026)

Kokoro-82M v1.0 ONNX (fp32, 2 threads, misaki G2P, `english_tts.py`, `POST /english/speak` -> MP3)
added to the same machine. Memory after boot about 5.7 GB used, 9.6 GB available.

| | before (Parakeet only) | after (Parakeet + Kokoro) |
|---|---:|---:|
| Amharic 5 s clip | 492 ms | 408 to 419 ms |
| Amharic 12 s clip | 1,756 ms | 1,611 to 1,625 ms |
| Amharic 30 s clip | 2,544 ms | 2,311 to 2,387 ms |
| English speech, 57 chars (3.8 s audio) | | 619 ms |
| English speech, 170 chars (10.3 s audio) | | 1,799 ms |

Again two different machines, so no Amharic slowdown at rest is visible. Worst case, Kokoro
speaking back to back (29 long lines in the run): Amharic 5 s 496 ms, 12 s 1,757 ms, 30 s 6,370 ms.

Names, ear proxy: 30 sentences with 79 Ethiopian names and words (Abebe, Tigist, Hawassa,
Mekelle, injera, birr ...), each voice heard back by Parakeet; a name counts when a heard word is
75% similar. Polly generative 59/79 (WER 20.4%), Kokoro plain misaki 52/79 (25.2%), Kokoro with the
lexicon and Amharic sound rules 62/79 (23.5%).
