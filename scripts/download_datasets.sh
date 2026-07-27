#!/usr/bin/env bash
# Download the parts of the benchmark that need no registration.
#
# Everything lands under datasets/, which is a good place for a symlink to a large disk.
# Only iSAID is automatable: its masks are on the Hub and its images are DOTA-v1.0.
# The layout and converters for all eight datasets are in
# repos/SegEarth-OV/dataset_prepare.md.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export HF_HUB_ENABLE_HF_TRANSFER=1

echo "########## iSAID masks (Hugging Face, ~212MB) ##########"
$PY - <<'PYCODE' || echo "!! failed; see repos/SegEarth-OV/dataset_prepare.md for the fallback"
from huggingface_hub import snapshot_download
p = snapshot_download("isaaccorley/isaid", repo_type="dataset",
                      local_dir="datasets/isaid/masks", local_dir_use_symlinks=False)
print("iSAID masks ->", p)
PYCODE

echo "########## DOTA-v1.0 images (~25GB) = the images iSAID annotates ##########"
echo "  (folder downloads are rate limited; rerun and gdown resumes)"
.venv/bin/gdown --folder 1gmeE3D7R62UAtuIFOB9j2M5cUPTwtsxK \
    -O datasets/isaid/dota_images/train || echo "!! DOTA train failed"
.venv/bin/gdown --folder 1n5w45suVOyaqY84hltJhIZdtVFD9B224 \
    -O datasets/isaid/dota_images/val   || echo "!! DOTA val failed"

cat <<'EOF'

########## the other seven datasets ##########
Follow repos/SegEarth-OV/dataset_prepare.md and run its converters unchanged:

  OpenEarthMap - LoveDA - ISPRS Potsdam - ISPRS Vaihingen - UAVid - UDD5 - VDD

Put each one at datasets/<name>, then link it into the fork so the SegEarth-OV3 configs
resolve, e.g.  ln -s "$PWD/datasets/potsdam" repos/SegEarth-OV-3/data/Potsdam

The official UAVid test labels are not released; see the caveat in the README.
EOF

du -sh datasets/isaid 2>/dev/null
echo "### download_datasets done ###"
