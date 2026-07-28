#!/usr/bin/env bash
# Create .venv with torch and the dependencies SAM3 / SegEarth-OV3 need.
#
# SAM3 itself is not installed: the canonical copy is the SegEarth-OV3 fork under repos/,
# picked up through PYTHONPATH. Installing the stock package would shadow it.
# FlashAttention-3 is Hopper only, so on Ampere it must stay uninstalled (use_fa3=False).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
UVPIP="uv pip install -p $PY"

echo "### torch 2.10.0 (cu128) ###"
if ! $UVPIP torch==2.10.0 torchvision --index-url https://download.pytorch.org/whl/cu128; then
  echo "!! torch==2.10.0 unavailable, falling back to the latest cu128 build"
  $UVPIP torch torchvision --index-url https://download.pytorch.org/whl/cu128
fi

echo "### dependencies ###"
# setuptools<81: SAM3's model_builder still imports pkg_resources. psutil is an
# undeclared dependency of the SAM3 predictor.
$UVPIP "setuptools<81" psutil ftfy regex timm einops scipy pillow \
       opencv-python-headless pycocotools huggingface_hub gdown

echo "### mmsegmentation stack (dataset layout + IoU metric; mmcv CUDA ops are shimmed) ###"
$UVPIP mmengine==0.10.7 mmcv-lite==2.1.0 mmsegmentation==1.2.2

echo "### check ###"
$PY - <<'PYCODE'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda,
      "available", torch.cuda.is_available(), "gpus", torch.cuda.device_count())
try:
    from sam3 import build_sam3_image_model
    print("SAM3 import OK")
except Exception as e:
    print("SAM3 import FAILED:", e, "-- clone the SegEarth-OV3 fork into repos/ first")
PYCODE
echo "### setup_env done ###"
