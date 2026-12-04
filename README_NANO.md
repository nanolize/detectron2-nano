<p>
  <img src=".github/Detectron2-Logo-Horz.svg" alt="Detectron2" width="300" />
</p>

# detectron2-nano

[![nanolized by nanolize](https://img.shields.io/badge/nanolized_by-nanolize-76B900?style=flat&labelColor=050607)](https://nvlabs.github.io/nanolize/)
[![Upstream](https://img.shields.io/badge/upstream-facebookresearch%2Fdetectron2%40247691a1-050607?style=flat&labelColor=16181B)](https://github.com/facebookresearch/detectron2/tree/247691a1c292654867deb35cabb27f18d75a1363)
[![Rewritten Tokens](https://img.shields.io/badge/rewritten_tokens-%E2%88%9236.0%25-76B900?style=flat&labelColor=050607)](#2-size--scope-breakdown)
[![Behavior Checks](https://img.shields.io/badge/behavior_checks-222%2F222_pass-76B900?style=flat&labelColor=050607)](#3-verification--benchmarks)
[![License](https://img.shields.io/badge/license-Apache--2.0-4C7614?style=flat&labelColor=050607)](LICENSE)
[![Verification Demo](https://img.shields.io/badge/demo-verification_report-76B900?style=flat&labelColor=050607)](https://nvlabs.github.io/nanolize/results/detectron2/)

A [*nanolize*](https://nvlabs.github.io/nanolize/) rewrite of [`facebookresearch/detectron2`](https://github.com/facebookresearch/detectron2/tree/247691a1c292654867deb35cabb27f18d75a1363) at commit `247691a1` — **36.0% fewer rewritten tokens**, keeping all **96 / 96 capabilities** and passing all **222 / 222 frozen behavior checks** and **2 / 2 CPU performance criteria**.

> The original upstream README is preserved in [`README.md`](README.md). To inspect the exact rewrite diff against the upstream snapshot, run `git diff bbb16aab 82f36d33` (the upstream snapshot and the rewrite, the first two commits of this repository).

---

## 1. Nanolization Summary

| Field | Value |
|---|---|
| **Upstream Repository** | [`facebookresearch/detectron2`](https://github.com/facebookresearch/detectron2) |
| **Base Commit** | [`247691a1c292654867deb35cabb27f18d75a1363`](https://github.com/facebookresearch/detectron2/tree/247691a1c292654867deb35cabb27f18d75a1363) (`247691a1`) |
| **License** | Apache License 2.0 ([`LICENSE`](LICENSE)) |
| **Domain / Language** | Object detection & segmentation · Python (with C++/CUDA operators) |
| **Scope** | `all` — **96 / 96** capabilities retained (`0` dropped) |
| **Rewritten Code Size** | `576,472 → 368,720` tokens (**−36.0%**, 63.96% retained) · `71,975 → 49,875` lines (**−30.7%**) · `450 → 420` files |
| **Kept Verbatim** | `224` files · `285,191` tokens (byte-identical to upstream) |
| **Whole Repository Size** | `861,663 → 653,911` tokens (**−24.1%**, 75.89% retained; source & config, excluding tests) |
| **Behavior Checks** | **222 / 222 passed** (`180` designed/recovered test files included under `tests/`) |
| **Installation Checks** | **3 / 3 passed** (build, install, import) |
| **Performance Criteria** | **2 / 2 CPU criteria passed** (`data-loading`; 3 GPU claims not measured in CPU-only run) |
| **Run Status** | `completed_with_gaps` (see [Section 4](#4-verification-scope--known-gaps)) |
| **Run Cost & Wall Time** | `$468.85` · `3h 20min` |
| **Harness & Agent** | *nanolize* (`main@2841a15f`) · Claude Fable 5.2 (`effort=high`, `scope=all`, `performance=on`) · `2026-12-02` |
| **Interactive Demo** | [nvlabs.github.io/nanolize/results/detectron2/](https://nvlabs.github.io/nanolize/results/detectron2/) |

---

## 2. Size & Scope Breakdown

Measured across source and configuration files (excluding tests):

| Category | Files (Orig → Nano) | Lines (Orig → Nano) | Tokens (Orig → Nano) | Token Change |
|---|---:|---:|---:|---:|
| **Rewritten code** (library, projects, tools, scripts) | 450 → 420 | 71,975 → 49,875 | 576,472 → 368,720 | **−36.0%** |
| **Kept verbatim** (unchanged bytes) | 224 → 224 | — | 285,191 → 285,191 | 0.0% |
| **Total (source & config, excl. tests)** | 674 → 644 | — | 861,663 → 653,911 | **−24.1%** |

**What was kept verbatim (224 files, 285,191 tokens):**
- **3 LVIS category tables** (`160,343` tokens)
- **21 native C++/CUDA operator files** explicitly whitelisted via `carry=detectron2/layers/csrc,projects/TensorMask/tensormask/layers/csrc` (`51,179` tokens)
- **189 configuration and support files** including 181 YAML configs (`43,619` tokens)
- **11 environment-gated files** that could not be tested in the CPU-only run environment: `export-caffe2` & `lightning-train-script` (8 files, `27,004` tokens), `mmdet-wrapper` (1 file, `2,461` tokens), and `tensormask-swap-align` (2 files, `585` tokens)

---

## 3. Verification & Benchmarks

### 3.1 Run Verification Summary

| Verification Track | Result | Notes |
|---|---|---|
| **Frozen behavior checks** | **222 / 222 pass** | Contract & recovered behavior tests captured on upstream before rewrite |
| **Installation checks** | **3 / 3 pass** | Package builds, installs, and imports cleanly |
| **Performance criteria** | **2 / 2 pass** | `benchmark-data` and `benchmark-data-advanced` (CPU, 5 reps, 20% tolerance) |
| **Upstream unit test replay (CPU)** | `303 pass / 1 fail / 29 skip` | Original: `307 pass / 1 fail / 29 skip`; same 1 failure on both; 1 test file (4 tests) imports a removed private helper |
| **Run cost & wall time** | `$468.85` · `3h 20min` | End-to-end *nanolize* rewrite run (queueing not counted) |

### 3.2 Post-Delivery Equivalence (Pretrained Inference & Training)

- **Pretrained Model Zoo inference (`6 / 6` bit-identical)**: Mask R-CNN R50-FPN (instance segmentation), Keypoint R-CNN R50-FPN (keypoint detection), and Panoptic FPN R50 (panoptic segmentation) were run on two public-domain photographs using identical pretrained weights. All **32 output fields** (boxes, scores, classes, masks, keypoints, panoptic maps/segments) are bit-identical, and all 6 visualizer outputs match pixel-for-pixel.
- **Fine-tuning trajectory (`180 / 180` full-precision identical)**: Fine-tuning Mask R-CNN R50-FPN from COCO Model Zoo weights on the 61-image balloon dataset with `DefaultTrainer` (30 iterations × 2 images, CPU, `seed=20261202`) produces identical values across all 6 loss terms (`total_loss`, `loss_cls`, `loss_box_reg`, `loss_mask`, `loss_rpn_cls`, `loss_rpn_loc`) at every iteration.

### 3.3 CPU Speed Benchmarks

Measured in alternating single-process runs on an Intel Xeon Gold 6442Y CPU (7 runs each, median reported; identical `gcc 11.4` C++ extension builds on both trees):

| Benchmark | Unit | Original | Nano | Speedup |
|---|---|---:|---:|---:|
| Mask R-CNN R50-FPN (800×800 image, 8 threads) | s / image | 0.691 | 0.691 | **1.00×** |
| Keypoint R-CNN R50-FPN (800×800 image, 8 threads) | s / image | 0.790 | 0.790 | **1.00×** |
| Panoptic FPN R50 (800×800 image, 8 threads) | s / image | 0.848 | 0.844 | **1.00×** |
| Build Mask R-CNN R50-FPN from config | ms | 362 | 361 | **1.00×** |
| Training data loader (2 workers, 12 batches of 4) | ms | 92.0 | 99.8 | **0.92×** |
| Data pipeline (1 process, 200 raw / 60 mapped / 15 batches) | ms | 118 | 114 | **1.04×** |

---

## 4. Verification Scope & Known Gaps

*nanolize* reports verification outcomes and boundaries explicitly rather than claiming complete equivalence:

- **Verification environment**: `CPython 3.10.12`, `torch 2.3.1+cpu`, `torchvision 0.18.1+cpu`, `linux/x86_64`, C++ extension compiled without CUDA (`gcc 11.4`). Optional packages `caffe2`, `pytorch_lightning`, and `mmdet` were not installed.
- **CPU-only run**: Tests requiring a CUDA GPU and 3 GPU performance claims (`trains-faster`, `benchmark-train`, `benchmark-eval`) were not measured in this run.
- **Recorded run gap (`original_checks_not_verified`)**: 42 original test functions across 17 checks left acceptance during test conversion (12 of which use only the public interface). Post-delivery replay observed 0 regressions on replayed tests.
- **Private helper removal**: 1 upstream test file (4 tests) imports an internal helper removed during simplification and cannot be imported directly on the nano tree.
- **Advisory size target**: The 50% token-reduction target was advisory and was not met under full-scope (`scope=all`) retention (`63.96%` of rewritten tokens retained; `−36.0%`).

---

## 5. Quick Start

### Installation

Requires Python ≥ 3.7 (verified on CPython 3.10), PyTorch with matching `torchvision`, and `gcc`/`g++`.

```bash
git clone https://github.com/nanolize/detectron2-nano.git
cd detectron2-nano

# Build and install in editable mode (compiles detectron2._C)
python -m pip install --no-build-isolation -e .
```

Set `FORCE_CUDA=1` when building CUDA operators without a visible GPU at build time.

### Basic Usage

```bash
# Run inference demo with a pretrained Model Zoo checkpoint
python demo/demo.py \
  --config-file configs/COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x.yaml \
  --input input.jpg \
  --opts MODEL.WEIGHTS detectron2://COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_3x/137849600/model_final_f10217.pkl

# Train or evaluate with default / lazy configs
python tools/train_net.py --num-gpus 8 --config-file configs/COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_1x.yaml
python tools/lazyconfig_train_net.py --config-file configs/new_baselines/mask_rcnn_R_50_FPN_100ep_LSJ.py
```

### Running Tests

```bash
# Run nanolize frozen contract tests
python -m pytest tests/nanolize_contracts

# Run unit tests
python -m pytest tests
```

---

## 6. Repository Layout & Differences from Upstream

### Layout

- `detectron2/` — Core library (`config`, `data`, `engine`, `evaluation`, `export`, `layers` + `layers/csrc`, `modeling`, `solver`, `structures`, `tracking`, `utils`)
- `configs/` — YAML configs and Python LazyConfigs for baselines
- `projects/` — `DeepLab`, `DensePose`, `MViTv2`, `Panoptic-DeepLab`, `PointRend`, `PointSup`, `Rethinking-BatchNorm`, `TensorMask`, `TridentNet`, `ViTDet`
- `tools/` & `demo/` — Training, evaluation, benchmarking, deployment, visualization, and inference scripts
- `datasets/` — Dataset preparation scripts
- `tests/` — Upstream unit tests plus 180 frozen contract and recovered behavior test files (`tests/nanolize_contracts/`, `test_nanolize_recovered_*.py`)

### Key Differences from Upstream (`247691a1`)

- **Consolidated modules**: 35 source files (primarily DensePose converters, samplers, and transforms) were merged into fewer modules (`32` internal module paths consolidated; `1` unused public symbol `Scores` removed; `0` contract names dropped).
- **Non-functional repo files trimmed**: GitHub Actions workflows, issue/PR templates, Sphinx docs markdowns, `GETTING_STARTED.md`, `INSTALL.md`, `MODEL_ZOO.md`, and per-directory READMEs were removed during nanolization.
- **Preserved documentation**: Upstream [`README.md`](README.md) is kept at the repository root with a top notice linking here, and [`LICENSE`](LICENSE) is preserved verbatim.
- **Inspecting exact changes**: Commit 1 (`bbb16aab`) is the unmodified upstream snapshot at `247691a1`; Commit 2 (`82f36d33`) applies the nanolized rewrite and documentation. Later commits change this document only.

---

## 7. About *nanolize*, License & Citation

[*nanolize*](https://nvlabs.github.io/nanolize/) rewrites a repository from scratch into a nano one — cutting code tokens while preserving selected behaviors under frozen verification.

- **Project Page**: [nvlabs.github.io/nanolize/](https://nvlabs.github.io/nanolize/)
- **Documentation**: [ggeeyyi.github.io/nanolize-docs/](https://ggeeyyi.github.io/nanolize-docs/)
- **Organization**: [github.com/nanolize](https://github.com/nanolize)

### License & Attribution

This repository is a derivative work of [Detectron2](https://github.com/facebookresearch/detectron2) and remains licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)). All original copyrights belong to the Detectron2 authors (Meta Platforms, Inc. / Facebook AI Research).

### Citation

If you use this codebase, please cite the original **Detectron2** project (and optionally ***nanolize***):

```bibtex
@misc{wu2019detectron2,
  author       = {Yuxin Wu and Alexander Kirillov and Francisco Massa and
                  Wan-Yen Lo and Ross Girshick},
  title        = {Detectron2},
  howpublished = {\url{https://github.com/facebookresearch/detectron2}},
  year         = {2019}
}

@techreport{nanolize2026,
  title  = {nanolize Code with Agents},
  author = {{nanolize Contributors}},
  year   = {2026}
}
```
