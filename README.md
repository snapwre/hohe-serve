# hohe-serve

Hohe ASR as a service. Audio in, Amharic out, a piece at a time.

```
POST /transcribe   multipart, field "audio", any format ffmpeg reads
  -> newline delimited JSON:
     {"partial": "ሰላም እን"}
     {"partial": "ሰላም እንደምን ናችሁ"}
     {"final": "ሰላም እንደምን ናችሁ", "seconds": 4.2, "compute_ms": 900}

GET /health        open, because the load balancer asks it and cannot send a header
```

## Other languages (langs.py)

Amharic is the default and is served exactly as before. Afaan Oromoo (and any
later language) is a second model on the same machine, chosen per request:

```
curl -H "x-language: om" -F audio=@clip.ogg http://localhost:8080/transcribe
curl -F language=orm -F audio=@clip.ogg http://localhost:8080/transcribe
```

`om`, `orm`, `oromo` and `afaan oromoo` all work; empty means Amharic; an
unknown language is 422, and a known one that this machine did not load is 503.
`GET /health` lists what is loaded under `languages`.

It is configuration, not code. `deploy/config.json` key `languages` is a list
of `{"code", "prefix", "name"}`; each prefix is a release folder in the work
bucket (the instance profile cannot read the release bucket, so copy it there
first). The machine reads `decoder.json` in that folder: for Oromo that is
pyctcdecode with the 5-gram in `lm/` and its unigram list (alpha 0.4, beta 0,
beam 64), with punctuation and language tags folded into the blank, exactly as
the scored runs did. Without decoder.json a language is decoded greedily. A
language that fails to load is left out and Amharic carries on. kenlm has no
wheel on PyPI, so the first machine builds one and leaves it in
`s3://<bucket>/hohe/wheels/`.

`/words` (timed captions) and `/translate` are Amharic only.

## Translation

The same machines also serve Hohe Translate (Amharic and English, both ways),
when `TRANSLATE_DIR` points at a CTranslate2 model folder that holds
`tokenizer.json`. Leave it unset and the service is ASR only.

```
POST /translate    JSON {"text": "ሰላም ነው። እንዴት ነህ?", "direction": "am->en"}
  -> {"translation": "...", "direction": "am->en",
      "sentences": [{"source": "...", "translation": "..."}],
      "computeMs": 420, "model": "hohe-translate v0.1"}
```

`direction` is `am->en`, `en->am` or `auto` (reads the script). Long text is split
into sentences, translated as one batch and joined again; the limit is
`TRANSLATE_MAX_CHARS` (5000). The `x-asr-secret` header applies as for ASR.

CPU is the default (int8). Moving to a GPU is configuration: `TRANSLATE_DEVICE=cuda`
and `TRANSLATE_COMPUTE_TYPE=float16` with the float16 build from the release, or in
`deploy/config.json` the keys `translate_device` and `translate_compute_type`
(plus a GPU instance type). `TRANSLATE_THREADS` sets CPU threads per translation.

## Streaming, without pretending

This is a CTC model. It reads a piece of audio in one pass instead of
generating word by word, so there is no honest way to emit a letter at a time.
What it does instead is cut the recording at its quietest instants into pieces
of about ten seconds, transcribe them in order, and send the transcript so far
after each one.

Two reasons that is the right design rather than a compromise:

**The cuts land in silence, not mid word**, so nothing is mangled at the seams
and no overlapping windows have to be stitched back together. The method is the
one the TikTok segmenter arrived at: do not look for a threshold, because
processed audio has no true silence, take the quietest instant near where the
cut wants to be.

**Cost grows faster than length.** Attention is quadratic, so one thirty second
pass costs far more than three ten second ones. Chunking makes the service
faster as well as more responsive.

## Run it yourself

Nothing here needs our account. One command, no GPU:

```
docker build -t hohe-asr .
docker run --rm -p 8080:8080 hohe-asr
```

It fetches the weights from Hugging Face on first start, loads them onto the
processor and serves on port 8080. Give it four cores if you can: eight is no
faster, two is about half the speed.

```
curl -F audio=@clip.ogg http://localhost:8080/transcribe
```

Any format ffmpeg reads works, including the .ogg a phone records and the .m4a
an iPhone produces. Set `ASR_SECRET` and send it as an `x-asr-secret` header to
require one; leave it unset and the service is open, which is right on a laptop
and wrong on the internet.

To serve your own fine-tune, mount it: `-v /path/to/model:/model`.

## More than one at a time

Since 11 Dec 2026 the unit of work on CPU is a piece (one ~10 s cut), not a
clip. `PIECE_WORKERS` workers (default: cores / `TORCH_THREADS`, with
`TORCH_THREADS` 2) run pieces from every clip in flight, and one clip keeps up
to `PIECE_WINDOW` (default: all workers) of its pieces going at once. So a lone
three minute clip uses every core instead of half of them, and under load the
pool serves the clip with the fewest pieces left first: a short clip arriving
behind a long one waits for one running piece, not the whole recording.

`CONCURRENCY` (default 8 on CPU) is now only admission: how many clips may be
decoded and waiting at once, which bounds memory. On a GPU the batcher
(`BATCH_MAX`, default 8) runs pieces of all clips together in one pass.

Measured in BENCH.md (11 Dec 2026): a 178 s clip on a four-core m8a.xlarge
went from 20.2 s to 11.5 s, a 10 s clip stayed at 1.1 s, and the text is
byte-identical. `GET /health` reports `piece_workers`, `threads_per_slot`,
`piece_window`, `capacity`, `max_seconds` and `default_seconds`.

Audio length: `DEFAULT_SECONDS` (180) applies when the caller sends no
`x-max-seconds`; a caller may ask for more, up to `MAX_SECONDS` (3600).

## Which machine

Measured, not guessed. The sweep is in
the bucket under `asr-eval/cpu-bench/`, and it times the model
at several clip lengths and thread counts, in fp32 and int8, so a smaller
instance can be read off the same run.

int8 dynamic quantisation on the linear layers is on by default on CPU. It
needs no calibration data and no export step, so it cannot drift away from the
weights that were evaluated. Set `INT8=0` to turn it off.

The service uses a GPU if it finds one and expects not to.

## Romanized Amharic (romanized.py)

Many people type Amharic in Latin letters ("endet neh", "sira tru new"). When
`TRANSLIT_DIR` points at the hohe-romanized CTranslate2 folder (a ByT5-small
fine-tune, roman to Fidel), `/translate` checks Latin-script input first:

- `direction: "am->en"` (or an instruction such as "to english") on Latin text: always converted.
- `direction: "auto"`: converted when `looks_romanized()` says the words are Amharic
  (English word list ratio, romanized cue words such as neh, nw, betam, and Amharic word shapes).
- `direction: "en->am"`: never converted.

A converted request is translated am->en from the Fidel reading, and the
response adds `"romanized_input": true`, `"fidel": "እንዴት ነህ"` and `"romanizedMs"`.
English words inside the line stay in Latin. On its own:

```
POST /romanized-to-fidel   JSON {"text": "endet neh"}
  -> {"fidel": "እንዴት ነህ", "looks_romanized": true, "computeMs": 60, "model": "hohe-romanized v0.1"}
```

`deploy/config.json` key `translit_prefix` names the model folder in the work bucket.
`HOMOPHONE_FOLD=1` (off by default, not approved for production) folds homophone
letters (ሐ/ኀ to ሀ, ሠ to ሰ, ዐ to አ, ፀ to ጸ) on the am->en source before translating.

## Translation extras (mtfix.py)

`mtfix.py` holds the steps around the model: it strips instruction phrases
("to english", "translate:", "ወደ እንግሊዝኛ") and uses them as a direction hint,
collapses looped output, and appends converted dates and clock times in
parentheses (Ethiopian and Gregorian calendars, Amharic and Western clock).
`python3 check_mtfix.py` runs its self-check. `--restart` is launch-before-
terminate, so one machine stays healthy during a deploy.

## Deploying it

```
deploy/launch.py --up        # create or update everything, print the address
deploy/launch.py --status
deploy/launch.py --restart   # after new code or new weights (--up first, it uploads serve.py and mtfix.py)
deploy/launch.py --down
```

**Spot, in an Auto Scaling Group.** Amazon takes the machine back with two
minutes of notice and the group starts another. That group is the watcher;
we write none. An interruption costs a few minutes, which is fine because the
bot queues clips and delivers them afterwards rather than failing.

**Internal load balancer.** The only client is the bot on the app server in the
same VPC, so nothing is exposed to the internet, there is no certificate to
issue and no DNS to own, and audio never leaves Amazon's private network. The
bot gets one stable address across every spot replacement, which is the point
of the balancer.

**No key in the user data.** The instance profile named in `deploy/config.json`
reads the bucket the weights live in, and the shared secret is pulled from SSM
at boot.

`serve.py` travels to the machine through S3 along with the weights, so a
replacement always starts from exactly what was last deployed. Change the code,
then `--up` to upload and `--restart` to roll it.

The browser demo later needs a public listener and a certificate. That is an
addition to this, not a different design.

## A second copy on the chat GPU box (since 25 Dec 2026)

hohelabs-api sends Amharic `/transcribe` first to `hohe-chat-gpu` port 8081, which runs this same `serve.py`
(copied from `s3://dataset-et-tts-work/hohe/` at setup) with the same `asr/v0.5` weights and ffmpeg, in fp16 on the
GPU; this CPU group is the fallback when that box is asleep, in maintenance or unhealthy. After `launch.py` uploads a
changed `serve.py` or helper, run `box.py apply` in `ml/tasks/llm/experiments/2026-11-28-chat-serve-l4/` so the box
serves the same code. Details: that folder's `serve/asr_setup.sh` and RESULTS.md.
