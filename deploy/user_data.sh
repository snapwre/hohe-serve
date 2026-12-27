#!/bin/bash
# What a fresh Hohe ASR machine does to itself. No SSH, no image to build.
#
# Everything it needs is in S3: the weights and serve.py. The instance profile
# already grants read on that bucket, so no key travels in this file.
#
# This runs on every replacement the Auto Scaling Group makes, which on spot is
# several times a week. Boot to answering is what matters, so torch comes from
# the CPU wheel index (a tenth of the size of the CUDA one) and the model is
# copied once to local disk.
exec > >(tee -a /var/log/hohe.log) 2>&1
set -x
BUCKET=@@BUCKET@@
# The weights may live in a different bucket from the code: the release bucket
# when a channel is deployed, the work bucket when a literal prefix is. ffmpeg
# and serve.py always come from BUCKET.
MODEL_BUCKET=@@MODEL_BUCKET@@
MODEL_PREFIX=@@MODEL_PREFIX@@
CODE_KEY=@@CODE_KEY@@

dnf install -y -q python3.11 python3.11-pip
# Amazon Linux ships no ffmpeg at all, in any repository, so a static build is
# kept in our own bucket beside the weights. The first machine learned this the
# hard way: it came up healthy, served /health happily, and returned 500 on
# every clip because ffmpeg was not there.
aws s3 cp "s3://$BUCKET/hohe/ffmpeg" /usr/local/bin/ffmpeg && chmod 755 /usr/local/bin/ffmpeg
/usr/local/bin/ffmpeg -version | head -1 || exit 1
python3.11 -m venv /opt/hohe && . /opt/hohe/bin/activate
pip install -q --upgrade pip
pip install -q torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
pip install -q "numpy<2" "transformers==4.57.6" fastapi==0.115.6 "uvicorn[standard]==0.34.0" \
    python-multipart==0.0.20 soundfile==0.13.1 ctranslate2 tokenizers

mkdir -p /model /opt/hohe/app
for f in model.safetensors config.json preprocessor_config.json tokenizer_config.json \
         vocab.json special_tokens_map.json added_tokens.json; do
  aws s3 cp "s3://$MODEL_BUCKET/$MODEL_PREFIX/$f" /model/ || exit 1
done
# Since v0.6 (27 Dec 2026) a release may carry decoder.json + lm/ (KenLM, decoded by
# pyctcdecode in serve.py) and MANIFEST.json (the name and version /health reports).
# Older releases have neither and decode greedily.
aws s3 cp "s3://$MODEL_BUCKET/$MODEL_PREFIX/MANIFEST.json" /model/ --only-show-errors || true
if aws s3 cp "s3://$MODEL_BUCKET/$MODEL_PREFIX/decoder.json" /model/ --only-show-errors; then
  aws s3 sync "s3://$MODEL_BUCKET/$MODEL_PREFIX/lm" /model/lm --only-show-errors || exit 1
fi
aws s3 cp "s3://$BUCKET/$CODE_KEY" /opt/hohe/app/serve.py || exit 1
aws s3 cp "s3://$BUCKET/${CODE_KEY%/*}/mtfix.py" /opt/hohe/app/mtfix.py || exit 1
aws s3 cp "s3://$BUCKET/${CODE_KEY%/*}/sensitive.py" /opt/hohe/app/sensitive.py || exit 1
aws s3 cp "s3://$BUCKET/${CODE_KEY%/*}/romanized.py" /opt/hohe/app/romanized.py || exit 1
aws s3 cp "s3://$BUCKET/${CODE_KEY%/*}/romanized_en.txt" /opt/hohe/app/romanized_en.txt || exit 1
aws s3 cp "s3://$BUCKET/${CODE_KEY%/*}/lexicon.py" /opt/hohe/app/lexicon.py || exit 1
aws s3 cp "s3://$BUCKET/${CODE_KEY%/*}/langs.py" /opt/hohe/app/langs.py || exit 1
aws s3 cp "s3://$BUCKET/${CODE_KEY%/*}/english.py" /opt/hohe/app/english.py || exit 1
aws s3 cp "s3://$BUCKET/${CODE_KEY%/*}/english_tts.py" /opt/hohe/app/english_tts.py || exit 1

# Speech languages beside Amharic, optional and never fatal: a language that
# cannot be fetched or built is left out and Amharic serves as before.
# LANG_SPECS is "code=prefix|name;..." with prefixes in BUCKET (release folders
# with decoder.json and lm/). The LM decoder needs pyctcdecode and kenlm; kenlm
# has no wheel on PyPI, so the first machine builds one and leaves it in
# s3://$BUCKET/hohe/wheels/ for every machine after it.
LANG_SPECS="@@LANG_SPECS@@"
LANG_MODELS=""
LM_OK=0
if [ -n "$LANG_SPECS" ] || [ -f /model/decoder.json ]; then
  LM_OK=1
  mkdir -p /opt/wheels
  if aws s3 cp "s3://$BUCKET/hohe/wheels/" /opt/wheels/ --recursive --exclude "*" --include "kenlm-*.whl" --only-show-errors \
     && ls /opt/wheels/kenlm-*.whl >/dev/null 2>&1; then
    pip install -q /opt/wheels/kenlm-*.whl || LM_OK=0
  else
    dnf install -y -q gcc-c++ python3.11-devel zlib-devel bzip2-devel xz-devel boost-devel cmake || true
    # pip builds kenlm with a fresh CMake 4, which refuses kenlm's old
    # cmake_minimum_required unless told the minimum policy to assume.
    if CMAKE_POLICY_VERSION_MINIMUM=3.5 pip wheel -q --no-deps -w /opt/wheels "kenlm==0.2.0" \
       && pip install -q /opt/wheels/kenlm-*.whl; then
      aws s3 cp /opt/wheels/ "s3://$BUCKET/hohe/wheels/" --recursive --exclude "*" --include "kenlm-*.whl" --only-show-errors || true
    else
      LM_OK=0
    fi
  fi
  pip install -q "pyctcdecode==0.5.0" || LM_OK=0
fi
# Without the LM packages Amharic still answers, greedily (/health says which).
[ "$LM_OK" = 1 ] || rm -f /model/decoder.json
if [ -n "$LANG_SPECS" ]; then
  IFS=';' read -ra SPECS <<< "$LANG_SPECS"
  for spec in "${SPECS[@]}"; do
    code="${spec%%=*}"; rest="${spec#*=}"; prefix="${rest%%|*}"; lname="${rest#*|}"
    dir="/model-$code"
    mkdir -p "$dir"
    if aws s3 sync "s3://$BUCKET/$prefix" "$dir" --only-show-errors --exclude "*.md" --exclude "selection.json"; then
      # Without the LM packages the folder still works, decoded greedily.
      [ "$LM_OK" = 1 ] || rm -f "$dir/decoder.json"
      aws s3 cp "s3://$BUCKET/${CODE_KEY%/*}/decoders/$code.json" "$dir/decoder.override.json" --only-show-errors || true
      LANG_MODELS="${LANG_MODELS:+$LANG_MODELS;}$code=$dir|$lname"
    fi
  done
fi
# Translation is optional: with no prefix the machine serves ASR only.
TRANSLATE_PREFIX=@@TRANSLATE_PREFIX@@
TRANSLATE_ENV=""
if [ -n "$TRANSLATE_PREFIX" ]; then
  mkdir -p /translate-model
  aws s3 sync "s3://$BUCKET/$TRANSLATE_PREFIX" /translate-model --only-show-errors || exit 1
  TRANSLATE_ENV="Environment=TRANSLATE_DIR=/translate-model
Environment=TRANSLATE_DEVICE=@@TRANSLATE_DEVICE@@
Environment=TRANSLATE_COMPUTE_TYPE=@@TRANSLATE_COMPUTE_TYPE@@
Environment=\"TRANSLATE_MODEL_NAME=@@TRANSLATE_NAME@@\""
fi

# Romanized Amharic converter, optional like translation. Shares the translation
# threads; small (about 300 MB int8).
TRANSLIT_PREFIX=@@TRANSLIT_PREFIX@@
TRANSLIT_ENV=""
if [ -n "$TRANSLIT_PREFIX" ]; then
  mkdir -p /translit-model
  if aws s3 sync "s3://$BUCKET/$TRANSLIT_PREFIX" /translit-model --only-show-errors; then
    TRANSLIT_ENV="Environment=TRANSLIT_DIR=/translit-model
Environment=TRANSLIT_THREADS=2
Environment=\"TRANSLIT_MODEL_NAME=@@TRANSLIT_NAME@@\""
  fi
fi

# English speech for the app interpreter, optional: Parakeet v2 int8 through onnx-asr, 2 threads.
ENGLISH_PREFIX=@@ENGLISH_PREFIX@@
ENGLISH_ENV=""
if [ -n "$ENGLISH_PREFIX" ]; then
  mkdir -p /english-model
  if aws s3 sync "s3://$BUCKET/$ENGLISH_PREFIX" /english-model --only-show-errors \
     && pip install -q "onnx-asr==0.13.0" "onnxruntime==1.32.0"; then
    ENGLISH_ENV="Environment=ENGLISH_DIR=/english-model
Environment=ENGLISH_THREADS=2"
  fi
fi

# English text to speech, optional: Kokoro-82M ONNX with misaki G2P, 2 threads. misaki without
# its extras, because spacy-curated-transformers would pull a newer torch over the pinned one.
KOKORO_PREFIX=@@KOKORO_PREFIX@@
KOKORO_ENV=""
if [ -n "$KOKORO_PREFIX" ]; then
  mkdir -p /kokoro-model /opt/wheels
  if aws s3 sync "s3://$BUCKET/$KOKORO_PREFIX" /kokoro-model --only-show-errors \
     && aws s3 cp "s3://$BUCKET/hohe/wheels/en_core_web_sm-3.8.0-py3-none-any.whl" /opt/wheels/ --only-show-errors \
     && pip install -q --no-deps "misaki==0.9.4" \
     && pip install -q "numpy<2" "onnxruntime==1.32.0" "spacy==3.8.21" "addict==2.4.0" "num2words==0.5.14" \
          "espeakng-loader==0.2.4" "phonemizer-fork==3.3.1" regex /opt/wheels/en_core_web_sm-3.8.0-py3-none-any.whl; then
    KOKORO_ENV="Environment=KOKORO_DIR=/kokoro-model
Environment=KOKORO_THREADS=2"
  fi
fi

# The secret is read at boot from SSM, so it is never in this file and never on
# disk in plain form beyond the unit's environment.
SECRET=$(aws ssm get-parameter --name @@SECRET_PARAM@@ --with-decryption --query Parameter.Value --output text 2>/dev/null || echo "")

cat > /etc/systemd/system/hohe.service <<UNIT
[Unit]
Description=Hohe ASR
After=network-online.target

[Service]
Environment=MODEL_DIR=/model
Environment=PORT=8080
Environment=ASR_SECRET=$SECRET
Environment=OMP_NUM_THREADS=@@THREADS@@
Environment=MKL_NUM_THREADS=@@THREADS@@
$TRANSLATE_ENV
$TRANSLIT_ENV
$ENGLISH_ENV
$KOKORO_ENV
Environment="LANG_MODELS=$LANG_MODELS"
ExecStart=/opt/hohe/bin/python /opt/hohe/app/serve.py
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable --now hohe.service

# The load balancer decides this machine is healthy by asking /health, so say
# clearly in the log when that first succeeds.
for i in $(seq 1 60); do
  sleep 5
  curl -sf -H "x-asr-secret: $SECRET" localhost:8080/health && { echo "HOHE READY"; break; }
done
