#!/bin/bash
# What a fresh Hohe ASR GPU machine does to itself (group hohe-asr-gpu).
#
# Boots from the AWS Deep Learning AMI (NVIDIA driver, CUDA and PyTorch already
# in /opt/pytorch), so nothing CUDA-shaped is installed here. Serves Amharic
# /transcribe and /words in fp16 with the batcher on (serve.py's CUDA
# defaults). Translation, romanized and Afaan Oromoo stay on the CPU group,
# which the API falls back to and sends those requests to directly.
exec > >(tee -a /var/log/hohe.log) 2>&1
set -x
BUCKET=@@BUCKET@@
MODEL_BUCKET=@@MODEL_BUCKET@@
MODEL_PREFIX=@@MODEL_PREFIX@@
CODE_KEY=@@CODE_KEY@@
PY=/opt/pytorch/bin/python3

aws s3 cp "s3://$BUCKET/hohe/ffmpeg" /usr/local/bin/ffmpeg && chmod 755 /usr/local/bin/ffmpeg
/usr/local/bin/ffmpeg -version | head -1 || exit 1
$PY -c "import torch; assert torch.cuda.is_available()" || exit 1
# torch, numpy and CUDA come with the AMI; only the serving packages are added.
$PY -m pip install -q "transformers==4.57.6" fastapi==0.115.6 "uvicorn[standard]==0.34.0" \
    python-multipart==0.0.20 soundfile==0.13.1 || exit 1

mkdir -p /model /opt/hohe/app
for f in model.safetensors config.json preprocessor_config.json tokenizer_config.json \
         vocab.json special_tokens_map.json added_tokens.json; do
  aws s3 cp "s3://$MODEL_BUCKET/$MODEL_PREFIX/$f" /model/ || exit 1
done
# serve.py imports these at the top even when translation is off.
for f in serve.py mtfix.py sensitive.py romanized.py romanized_en.txt lexicon.py langs.py; do
  src="$CODE_KEY"; [ "$f" = serve.py ] || src="${CODE_KEY%/*}/$f"
  aws s3 cp "s3://$BUCKET/$src" "/opt/hohe/app/$f" || exit 1
done

SECRET=$(aws ssm get-parameter --name @@SECRET_PARAM@@ --with-decryption --query Parameter.Value --output text 2>/dev/null || echo "")

cat > /etc/systemd/system/hohe.service <<UNIT
[Unit]
Description=Hohe ASR (GPU)
After=network-online.target

[Service]
Environment=MODEL_DIR=/model
Environment=PORT=8080
Environment=ASR_SECRET=$SECRET
Environment=BATCH_MAX=@@BATCH_MAX@@
# Kernels compiled for this GPU on first use are kept on disk, so a restart
# does not pay the 45 s again (serve.py warms up before /health says yes).
Environment=CUDA_CACHE_MAXSIZE=4294967296
ExecStart=$PY /opt/hohe/app/serve.py
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable --now hohe.service

for i in $(seq 1 60); do
  sleep 5
  curl -sf localhost:8080/health && { echo "HOHE READY"; break; }
done
