# USAF — Ultra Sparse Adaptive Fine-Tuning

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE) [![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://python.org) [![Status](https://img.shields.io/badge/Status-Alpha_1.0-orange)]()

Experimental sparse fine-tuning prototype for Mixture-of-Experts (MoE) models on consumer hardware.

On the reference run (**Qwen3-30B-A3B**), the root `train.py` script trains **24,159,176 / 4,831,838,208** expert parameters (**0.50%**) plus the router on a single **12 GB AMD Radeon RX 6750 XT** via DirectML on Windows.

> **Scope note:** This is an **Alpha research prototype**, not a universal CLI. The reference 30B run came from the root `train.py` script using locally pre-quantized weights (`experts_q4.pt`). Currently only **Qwen3-MoE** is verified to run end-to-end.

---

## Method Overview

- **Sparse expert updates (0.5% active):** an initial importance pass selects the highest-gradient-magnitude positions in each fused expert tensor; only those active indices are updated with `SparseAdam`.
- **Router co-training:** the gating network is trained jointly with its own SGD optimizer alongside the sparse experts.
- **Dynamic reselection (RigL):** every `RESELECT_EVERY` steps (default `50`), a dense pass drops underperforming weights and grows replacements while keeping the active fraction fixed at 0.5%.
- **4-bit quantized base + resident fp16 caching:** expert weights are stored in USAF's asymmetric per-group (128) 4-bit format (`usaf/quantization.py`). Trainable layers keep fp16 copies in RAM so dequantization runs once per layer instead of every forward pass.

## Feature Comparison

Structural comparison only — no side-by-side benchmark against LoRA, QLoRA, DoRA, Full FT, or random-selection baselines has been run in this repository.

| Property | USAF | LoRA | QLoRA | DoRA | Full FT |
|---|---|---|---|---|---|
| Trains expert weights directly | Yes | No (adapters) | No (adapters) | No (adapters) | Yes |
| Trains router | Yes | No | No | No | Yes |
| Measured on 12 GB AMD (DirectML) | Yes | Not run | Not run | Not run | Not run |
| Active set updates dynamically (RigL) | Yes | No | No | No | N/A |

## Measured Runs

### 1. DirectML Reference Run (`RX 6750 XT 12 GB`, root `train.py`)

Numbers below are taken directly from [`logs/qwen3_12h_final.jsonl`](logs/qwen3_12h_final.jsonl) and [`logs/train_final.log`](logs/train_final.log):

- **Model:** Qwen3-30B-A3B (180 steps, 371 train + 10 eval blocks of 512 tokens, 189,952 train tokens)
- **Active parameters:** `24,159,176 / 4,831,838,208` (`0.5000%`) + router

| Metric | Value | Notes |
|---|---|---|
| Train loss (step 1 → step 180) | `1.4316` → `0.9985` | Single steps are noisy (`min=0.5742`, `max=2.0273`) |
| Train loss (mean first 10 → last 10) | `1.4295` → `1.1654` | `-18.5%` (`-18.6%` vs step 1) |
| In-domain perplexity (step 30 → 180) | `2.83` → `2.76` | **First logged eval is at step 30, not step 0** |
| Held-out perplexity (step 30 → 180) | `4.52` → `4.24` | `-6.2%` on separate held-out split |
| Non-finite / skipped steps | `0 / 180` | fp16 with manual loss scaling |
| Throughput (all 180 steps) | `8.80 tok/s` median (`8.47` mean) | `8.73 tok/s` mean on 174 non-eval steps (max `9.60`) |
| Non-eval step time (174 steps) | `116.8 s` median (`117.5 s` mean) | Range `106.9–145.2 s` |
| Eval step time (6 steps, every 30) | `1,136.5–1,223.7 s` each | `7,047.9 s` (`1.96 h`) total |
| Total wall clock | `7.64 h` (`27,487.6 s`) | `7.8 h` end-to-end incl. startup (`train_final.log`) |
| Peak RAM | `19.0 GB` | Median `14.8 GB` |

*Known log bug:* the final summary line printed in `logs/train_final.log` displays `4.52 -> 1.00` instead of `4.52 -> 4.24`; the per-step `[eval 180]` line and `logs/qwen3_12h_final.jsonl` record the true final values (`in-domain ppl=2.76`, `held-out ppl=4.24`).

### 2. RigL Reselection Passes (Logged)

| Step | Duration | Kept / 24,159,176 | Turnover |
|---|---|---|---|
| 50 | `214 s` | `1,915,870` | `92.1%` |
| 100 | `218 s` | `1,364,238` | `94.4%` |
| 150 | `219 s` | `4,316,618` | `82.1%` |

> **Methodological caveat:** 82–94% of the active set churns on each reselection pass. Without a controlled random-selection baseline (0.5% random weights, same steps and GPU), this run alone cannot isolate the benefit of gradient-based importance selection from training the router + arbitrary sparse weights.

### 3. Per-Step Eval Curve

Logged every 30 steps in `logs/qwen3_12h_final.jsonl`:

| Step | Eval Loss | In-domain PPL | Held-out Loss | Held-out PPL |
|---|---|---|---|---|
| 30 | `1.0395` | `2.83` | `1.5088` | `4.52` |
| 60 | `1.0334` | `2.81` | `1.4811` | `4.40` |
| 90 | `1.0264` | `2.79` | `1.4557` | `4.29` |
| 120 | `1.0187` | `2.77` | `1.4504` | `4.26` |
| 150 | `1.0201` | `2.77` | `1.4567` | `4.29` |
| 180 | `1.0169` | `2.76` | `1.4455` | `4.24` |

### 4. CUDA Benchmark (`1× NVIDIA Tesla T4`, Kaggle)

A separate short benchmark on a single Tesla T4 (16 GB) is logged in [`benchmarks/cuda_t4.md`](benchmarks/cuda_t4.md) and [`benchmarks/cuda_t4_run.log`](benchmarks/cuda_t4_run.log):

- **Config:** Qwen3-30B-A3B, 4 trainable layers (44–47), `FRAC=0.5%` (`12,079,588` active params), `seq_len=256`, 4-sample overfit pool (20 steps)
- **Results:** `4.5 tok/s` (`56.8 s/step`), `8.0 GB` VRAM peak, `15.8 GB` host RAM peak, `0 / 20` skipped, probe loss `1.6807 → 1.1895`.

## Model Family Support (Actual Status)

| Family | Quantize | Train | Current Status |
|---|---|---|---|
| **Qwen3-MoE** | Works | Works | Only family verified end-to-end (30B DirectML & T4 runs via root `train.py`) |
| **Mixtral** | Fails | — | `block_sparse_moe.experts.N.w1/w2/w3` layout is not yet handled by the quantizer |
| **OLMoE** | Works | Fails | `olmoe_dml.py` does not implement `_grad_capture` |
| **DeepSeek-V3 / MoE** | Fails | — | Dense leading layers (`first_k_dense_replace`) are not yet supported |

## Backend Status

| Component | Status |
|---|---|
| DirectML (AMD / Windows) | Used for the 180-step 30B reference run (`logs/train_final.log`) |
| CUDA (single GPU) | Tested on 1× Tesla T4 (`benchmarks/cuda_t4.md`) |
| Multi-GPU (`DataParallel`) | Not effective for the manual per-layer training loop |
| CPU fallback | Automatic when `torch-directml` is unavailable or incompatible |
| Vulkan kernels (`usaf/vulkan`) | Optional; numerically tested against PyTorch. `usaf/qwen3_layer_vk.py` is experimental and unused by entry points |

## Quick Start

```bash
pip install -e .

# AMD / Windows GPUs
pip install -e ".[dml]"
```

```bash
# Reference DirectML / CPU-fallback runner (requires pre-quantized experts_q4.pt)
python train.py
```

## The `usaf` CLI

`pip install -e .` also installs `usaf`, the maintained trainer (`usaf/train.py`); the root `train.py` is the older reference script.

```bash
usaf --model ibm-granite/granite-3.1-1b-a400m-base --dataset data.jsonl --cuda --steps 200 --eval-file eval.jsonl
```

`--selection random` trains a randomly chosen set of the same size, as a control for the gradient selection, and `--selection none` trains the router alone, with no expert weight. `python tools/baseline_lora.py` trains LoRA on the same layers with a matching budget, on the same data and metric. `usaf --help` lists every option. GraniteMoe has been run end to end on a tiny CPU test model; the tables below only report the runs that were measured.

## Using Your Own Model

### 1. Prepare a tokenized JSONL dataset

Each line must contain `input_ids` and `labels` of equal length. **Do not pre-shift `labels`** — the training loop performs the causal shift internally:

```json
{"input_ids": [1, 2, 3, ...], "labels": [1, 2, 3, ...]}
```

### 2. Quantize expert weights

USAF uses its own asymmetric per-group (128) 4-bit packing with fp16 scales and zero-points (`usaf/quantization.py`). Use `quantize_4bit(weights, group_size=128)` for each `gate_up_proj` and `down_proj` tensor and save the dictionary as `experts_q4.pt` inside `QUANT_PATH`.

### 3. Configure via environment variables

| Variable | Default | Description |
|---|---|---|
| `SRC_MODEL` | `Qwen3-30B-A3B` | Base model directory or HF id |
| `QUANT_PATH` | `checkpoints/<SRC>_q4` | Directory containing `experts_q4.pt` |
| `DATASET_PATH` | `data/train_dataset_12h.jsonl` | Training JSONL path |
| `HELDOUT_PATH` | `data/eval_heldout_12h.jsonl` | Held-out eval JSONL path |
| `TRAIN_FROM` | `40` | First trainable layer (clamped to model depth) |
| `FRAC` | `0.005` | Active expert weight fraction (0.5%) |
| `STEPS` | `180` | Total training steps |
| `EPOCHS` | `0` | If > 0, recompute `STEPS` from dataset size |
| `MICROBATCH` | `4` | Sequences per micro-batch |
| `ACCUM` | `1` | Gradient accumulation steps |
| `LR_PEAK` | `2e-4` | Peak learning rate (cosine decay) |
| `RESELECT_EVERY` | `50` | RigL reselection period (steps) |
| `RESELECT_DROP` | `0.1` | Fraction of active elements eligible to swap |
| `EVAL_EVERY` | `15` | Eval period (steps; reference run used `30`) |
| `SKIP_FINAL_EVAL` | `0` | Set `1` to skip final eval |
| `USE_CUDA` | `0` | Set `1` for NVIDIA CUDA |
| `USE_AMP` | `1` | cuDNN benchmark + TF32 (CUDA only) |
| `USE_MULTI_GPU` | `1` | DataParallel (CUDA only) |
| `USE_VK` | `0` | Optional Vulkan Q/K/V projection path |
| `USE_VK_DEQUANT` | `0` | Optional Vulkan dequant (off by default) |
| `FROZEN_CACHE_N` | `0` | Number of samples to cache (`0` = all) |

### Optional: building the Vulkan kernels

Requires the Vulkan SDK (`glslc`), CMake 3.20+, and `pybind11`:

```bash
pip install pybind11
cmake -S usaf/vulkan -B build -DCMAKE_BUILD_TYPE=Release \
      -DPython3_EXECUTABLE=$(which python)
cmake --build build --config Release
PYTHONPATH=build/Release python -m pytest tests/test_vulkan_kernels.py -q
```

## Known Limitations & Testing Notes

- Several test files under `tests/` still reference hardcoded local Windows paths (`C:\Users\hm\Projects\...`) and are skipped or fail outside the original workstation.
- No controlled comparison exists yet against LoRA, QLoRA, DoRA, router-only, or random-selection 0.5% baselines on the same task/GPU/seed.
- `torch-directml` compatibility depends on older PyTorch versions.

## License

Apache 2.0. See [LICENSE](LICENSE). Contributions: [CLA](CLA.md).
