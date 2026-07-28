# Few-Shot Open-Vocabulary Remote Sensing Segmentation via Textual Inversion

This repository contains the official implementation of *Few-Shot Open-Vocabulary Remote Sensing
Segmentation via Textual Inversion*. It builds on a frozen
[SegEarth-OV3](https://github.com/earth-insights/SegEarth-OV-3), which is used unmodified, and
follows its environment and data format.

## Overview

Open-vocabulary segmentation labels arbitrary categories from a text query without per-class
training, yet on overhead imagery it underperforms on categories it handles reliably elsewhere.
The usual reading is that the segmentation model is the limitation. We find instead that much of
the gap sits in the text query: a class name is chosen for how a category looks on the ground, so
it can be a weak address into the vision-language space when the same category is seen from above.

<p align="center">
  <img src="assets/motivation.png" width="88%" alt="Motivation">
</p>

Not every failure has the same cause. `storage tank` is missed by the name the model uses but
recovered by a better one, so its failure was nominal. `ground track field` is reached by no name
in the candidate set and needs an address that is learned rather than written. Separating the two
is the core of the study.

## Method

<p align="center">
  <img src="assets/framework.png" width="98%" alt="Framework and token trajectory">
</p>

We recover the address by textual inversion. A small set of pseudo-word embeddings is fitted on a
few support masks while every module of the segmenter stays frozen, and gradients reach only the
learnable token. The loss mirrors the score the model ranks categories by at inference, with the
hard maximum over its two read-outs softened by a log-sum-exp, the presence score supervised on
its own so an early presence near zero cannot stall the fit, and a cross-class negative that keeps
one category from spreading onto a visually similar sibling.

The support is then discarded and the category is queried by the learned token alone, so inference
stays text only and the enrolled categories compete with the ones left on their names in a single
full-vocabulary argmax. The right panel projects each category from its name initialization to the
learned token: the token leaves the name and settles somewhere else rather than refining it in
place.

## Key Results

### Across eight remote sensing datasets

mIoU in percent, as mean and standard deviation over three support draws chosen by seed, one block
per shot count. `Avg` is the mean over the eight datasets, and bold marks the best few-shot method
per column within a block. This repository implements our method and the zero-shot reference;
Name Ensemble, SegRAG and FSS-SAM3 are reproductions of published work, run under this same
protocol but not redistributed here.

**References that do not use support.** The fully supervised reference is a SegFormer-b0 trained
on full data, with values taken from SegEarth-OV3.

| Method | iSAID | LoveDA | OpenEarthMap | Potsdam | VDD | UAVid | Vaihingen | UDD5 | Avg |
|---|---|---|---|---|---|---|---|---|---|
| Zero-shot | 27.4 | 47.4 | 44.1 | 57.9 | 64.5 | 58.6 | 60.8 | 71.7 | 54.0 |
| Name Ensemble | 31.0 | 40.9 | 39.4 | 55.5 | 64.5 | 58.6 | 62.4 | 59.5 | 51.5 |
| Fully supervised | 36.2 | 50.0 | 64.4 | 74.3 | 62.9 | 59.7 | 61.2 | 56.5 | 58.2 |

**One support mask.**

| Method | iSAID | LoveDA | OpenEarthMap | Potsdam | VDD | UAVid | Vaihingen | UDD5 | Avg |
|---|---|---|---|---|---|---|---|---|---|
| SegRAG | 31.5±1.9 | 38.6±1.1 | 41.6±0.3 | 55.9±0.7 | 63.8±0.3 | 58.9±0.7 | 61.9±1.2 | 63.4±0.3 | 52.0 |
| FSS-SAM3 | 31.8±0.7 | **42.8±1.0** | 34.7±1.2 | **60.0±0.4** | 64.7±2.2 | 55.9±4.8 | **63.4±1.3** | 56.5±3.0 | 51.2 |
| **Ours** | **32.1±1.9** | 33.4±1.0 | **44.0±2.4** | 56.7±4.6 | **65.2±8.3** | **65.3±1.1** | 61.9±1.0 | **66.0±2.5** | **53.1** |

**Five support masks.**

| Method | iSAID | LoveDA | OpenEarthMap | Potsdam | VDD | UAVid | Vaihingen | UDD5 | Avg |
|---|---|---|---|---|---|---|---|---|---|
| SegRAG | 38.2±1.5 | 39.9±0.4 | 44.1±1.1 | 56.6±1.2 | 63.9±0.7 | 59.3±0.4 | 64.4±1.0 | 65.2±1.4 | 54.0 |
| FSS-SAM3 | 37.3±0.2 | **45.7±2.0** | 37.7±0.3 | **65.3±0.6** | 65.4±1.8 | 60.1±1.0 | **67.0±1.0** | 59.6±1.5 | 54.8 |
| **Ours** | **42.7±1.7** | 42.9±3.7 | **53.0±2.9** | 64.6±1.4 | **75.8±2.4** | **69.6±0.3** | 63.8±1.6 | **70.6±0.7** | **60.4** |

**Ten support masks.**

| Method | iSAID | LoveDA | OpenEarthMap | Potsdam | VDD | UAVid | Vaihingen | UDD5 | Avg |
|---|---|---|---|---|---|---|---|---|---|
| SegRAG | 39.9±0.5 | 41.1±0.5 | 44.3±2.3 | 57.7±1.2 | 65.8±1.5 | 61.2±0.7 | 65.9±1.3 | 62.6±1.5 | 54.8 |
| FSS-SAM3 | 37.7±1.5 | 45.6±0.5 | 35.2±1.1 | 65.1±1.1 | 65.1±3.1 | 62.3±2.4 | **67.3±1.9** | 59.5±0.8 | 54.7 |
| **Ours** | **43.2±1.2** | **48.3±0.8** | **55.0±2.0** | **65.5±0.5** | **76.7±0.1** | **68.7±0.5** | 67.1±0.8 | **71.3±0.6** | **62.0** |

### Per-class results on iSAID

Per-class IoU in percent at five support masks, for the five categories whose zero-shot IoU is
below ten, as mean and standard deviation over three support draws. `Mean` is the mean over the
five categories. The full sixteen-way mIoU rises from 27.4 to 42.7 while the rest of the
vocabulary stays on its names.

| Method | Storage tank | Baseball diamond | Basketball court | Ground track field | Soccer field | Mean |
|---|---|---|---|---|---|---|
| Zero-shot | 2.8 | 3.1 | 7.5 | 0.4 | 5.5 | 3.9 |
| Name Ensemble | 61.3 | 3.8 | 6.1 | 3.7 | 14.6 | 17.9 |
| SegRAG | 51.9±6.5 | **45.8±2.2** | 13.6±3.4 | 6.5±0.9 | **37.9±14.4** | 31.1±1.8 |
| FSS-SAM3 | 31.7±15.6 | 42.0±1.9 | 11.5±2.3 | 7.0±2.4 | 32.5±8.4 | 24.9±0.3 |
| **Ours** | **71.6±5.4** | 36.9±8.1 | **33.0±10.1** | **33.6±0.6** | 21.9±9.7 | **39.4±3.2** |

The two kinds of failure separate cleanly here. Storage tank is already recovered by a better
name, from 2.8 to 61.3. Ground track field is barely moved by renaming, from 0.4 to 3.7, and is
reached only by the learned token at 33.6. The visual methods keep an edge on baseball diamond and
soccer field, which marks the boundary where the difficulty is visual rather than nominal.

## Installation

```bash
git clone https://github.com/ROKMC1250/FewShot-OVRS-TI
cd FewShot-OVRS-TI

# uv venv (python 3.11) + torch 2.10 (cu128) + the SAM3 and mmsegmentation dependencies
bash scripts/setup_env.sh
```

`scripts/setup_env.sh` uses [uv](https://github.com/astral-sh/uv) to create `.venv`. To install
with plain pip instead, follow the header of `requirements.txt`.

SAM3 is **not** installed from PyPI. The canonical SAM3 code for this project is the SegEarth-OV3
fork, which is the only version that exposes the object score, the semantic mask logits and the
presence score that our objective needs. Clone the upstream repositories next to the code.
SegEarth-OV3 is used exactly as released; the two converter repositories need the one-line
Pillow fix noted under Data Preparation:

```bash
mkdir -p repos
git clone https://github.com/earth-insights/SegEarth-OV-3 repos/SegEarth-OV-3
git clone https://github.com/likyoo/SegEarth-OV           repos/SegEarth-OV      # dataset converters
git clone https://github.com/open-mmlab/mmsegmentation    repos/mmsegmentation   # iSAID converter
```

`train.py` and `evaluate.py` set `PYTHONPATH` themselves, so nothing else has to be exported.
The shim under `fewshot_ti/mmseg_shim` replaces the compiled mmcv operators with stubs, which is safe
because SAM3 never calls them, and it lets `mmcv-lite` stand in for a full mmcv build under
torch 2.10.

### SAM3 weights

The SAM3 checkpoint is gated on the Hugging Face Hub, so request access at
[facebook/sam3](https://huggingface.co/facebook/sam3) and log in once:

```bash
hf auth login
```

Nothing else is needed. The first run downloads `sam3.pt` (3.4 GB) into the Hugging Face
cache and every later run reads it from there. To reuse a copy you already have instead of
downloading again, point the config at it:

```bash
python evaluate.py --method ti --dataset isaid --fold w10 --shots 5 --gpus 0 \
  --set eval.sam3_checkpoint=/path/to/sam3.pt
```

The BPE tokenizer comes from the SegEarth-OV3 checkout, and the learned tokens are written
under `results/`, so the checkpoint is the only weight file involved.

## Data Preparation

All eight datasets use the SegEarth-OV3 layout and are prepared with the official SegEarth-OV
converters, unchanged: 512×512 at stride 256 for Potsdam and Vaihingen, the official split for
LoveDA, and so on. Everything lives under `datasets/`, which is a good place for a symlink to a
large disk. The automatable downloads are wrapped in one script:

```bash
bash scripts/download_datasets.sh    # iSAID masks (HF) + DOTA images (gdown)
```

### iSAID

iSAID ships annotations only; the images are DOTA-v1.0. After both are in place, tile them into
patches with the mmsegmentation converter, which is the tiling SegEarth-OV3 evaluates on (896×896
at overlap 384, giving 11,644 validation patches):

```bash
python repos/mmsegmentation/tools/dataset_converters/isaid.py datasets/isaid
.venv/bin/python scripts/prepare_isaid.py --index --split val    # support candidate index
```

Support masks are drawn from a held-out part of the validation split and those patches are
excluded from evaluation, so no support patch is ever scored.

> On Pillow 12 the converters write label patches through a mode-`P` round trip that no longer
> preserves the palette indices, which silently corrupts the ground truth. Save the label patches
> as mode-`L` instead. This affects the SegEarth-OV converters for the other datasets as well.

### The other seven datasets

Link each prepared dataset into the fork so that the SegEarth-OV3 configs resolve:

```bash
ln -s "$PWD/datasets/potsdam" repos/SegEarth-OV-3/data/Potsdam     # and likewise for the rest
```

Support is drawn from the training split and evaluation runs on the disjoint test split.

> **UAVid caveat.** The official UAVid test labels are not publicly released, so we tile a local
> copy of the sequences and evaluate on that split. Our UAVid numbers are therefore valid for
> comparing methods against each other under an identical protocol, but they are **not**
> comparable to published UAVid results. Support masks are held out from the evaluation pool.

### Expected layout

`datasets/` ships as an empty skeleton, and the downloads and converters fill it in. These are
the paths `fewshot_ti/data.py` and `fewshot_ti/datasets.py` resolve, so a dataset in the wrong
place fails at load time rather than silently:

```
datasets/
├── isaid/            img_dir/{train,val}/*.png      ann_dir/{train,val}/*_instance_color_RGB.png
├── loveda/           img_dir/{train,val}/*.png      ann_dir/{train,val}/*.png
├── potsdam/          img_dir/{train,val}/*.png      ann_dir/{train,val}/*.png
├── vaihingen/        img_dir/{train,val}/*.png      ann_dir/{train,val}/*.png
├── uavid/            img_dir/test/*.png             ann_dir/test/*.png
├── openearthmap/     {train,val}/images/*.tif       {train,val}/labels/*.tif
├── udd5/             {train,val}/src/*.JPG          {train,val}/gt/*.png
└── vdd/              {train,test}/src/*.JPG         {train,test}/gt/*.png
```

Two of the splits are not the ones the dataset ships by default: iSAID draws its support from a
held-out part of `val` because that is where the tiled annotations are, and UAVid has only the
locally tiled `test` pool, from which the support patches are removed.

`datasets/` is a good place for a symlink to a large disk; point either the directory itself or
the individual dataset directories at it.

## Training

`train.py` fits the pseudo-word tokens and writes them to
`results/<dataset>/tokens/<tag>/tokens.pt`. The segmenter stays frozen throughout and the
evaluation split is never touched.

```bash
# iSAID: enroll only the categories whose zero-shot IoU is below the threshold
python train.py --dataset isaid --fold w10 --shots 5 --seed 0 --lr 1e-2 3e-2 --gpus 0,1

# any of the other seven datasets: every foreground category is enrolled
python train.py --dataset potsdam --shots 5 --seed 0 --gpus 0
```

Passing several learning rates fits one candidate per rate, one GPU each, and keeps per category
the candidate with the best fit on its own support. That is the recipe behind the reported iSAID
numbers; a single `--lr 1e-2` is enough elsewhere.

The iSAID enrollment sets are defined by `ISAID_WEAK_SETS` in `fewshot_ti/data.py`: `w10` is the
five categories used for the main result, `w15` and `w20` extend it. Everything else is
configuration, which lives in `configs/fewshot/<method>.yaml` merged over `base.yaml`; the command
line carries only the experiment axes and `--set key=value` overrides. Every run writes its fully
resolved config to `<rundir>/config.yaml`, so the settings behind a number stay recoverable.

## Evaluation

`evaluate.py` shards the evaluation split over the given GPUs, sums the per-shard areas and
reports per-class IoU, which is identical to running the split on one GPU. Scoring is a single
full-vocabulary argmax with the dataset's background threshold, the same rule for both methods.

```bash
# ours, reading the tokens train.py produced for the same axes
python evaluate.py --method ti --dataset isaid --fold w10 --shots 5 --seed 0 --gpus 0,1,2,3

# zero-shot lower bound over the full sixteen-way vocabulary
python evaluate.py --method zero_shot --dataset isaid --gpus 0,1,2,3

# the other seven datasets take --dataset in place of --fold
python evaluate.py --method ti --dataset potsdam --shots 5 --seed 0 --gpus 0,1,2,3
```

Results land in `results/<dataset>/<method>_<tag>/` with `metrics.txt`, the resolved config,
per-shard areas and predictions. `--shots 1` and `--shots 10` reproduce the other two blocks of
the main table; rerunning `train.py` and `evaluate.py` at `--seed 1` and `--seed 2` gives the
other two support draws that the reported mean and standard deviation are taken over.

On iSAID the text channels of the categories left on their names are the same in every run, so
they can be cached once per enrollment set and reused for roughly a threefold speedup. The same
pass is a full zero-shot evaluation, so it also checks the setup:

```bash
python evaluate.py --dataset isaid --fold w10 --build-cache --gpus 0,1,2,3
```

## License

Apache-2.0. The datasets and the SAM3 weights are distributed under their own licenses.

## Citation

```bibtex
@inproceedings{heo2026fewshot,
  title={Few-Shot Open-Vocabulary Remote Sensing Segmentation via Textual Inversion},
  author={Heo, Junhyuk and Park, Junghwan},
  year={2026}
}
```
