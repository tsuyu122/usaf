# USAF: Ultra Sparse Adaptive Fine-Tuning

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE) [![CI](https://github.com/tsuyu122/usaf/actions/workflows/ci.yml/badge.svg)](https://github.com/tsuyu122/usaf/actions/workflows/ci.yml)

A research prototype for sparse fine-tuning of Mixture-of-Experts (MoE) models on consumer
hardware: instead of adding adapters, it trains a small fixed fraction of the expert weights
in place, together with the router.

## What it is

- **Sparse expert updates.** An importance pass picks the positions with the largest gradients
  in each expert tensor (0.5% by default). Only those are updated, with `SparseAdam`.
- **Router training.** The gating weights are trained with their own SGD optimizer at a
  hundredth of the expert learning rate.
- **Reselection (RigL-style).** Every `--reselect-every` steps (default 50) a dense pass drops
  the weights that moved least and grows others, keeping the active count fixed.
- **4-bit experts.** Expert weights are stored in a 4-bit per-group format
  (`usaf/quantization.py`); trainable layers keep fp16 copies in host RAM.

Unlike LoRA-style methods, the result changes the expert weights themselves. That is a
structural difference, not a demonstrated advantage.

## Status

Alpha (`1.0.0-alpha.1`). The one full-size run was made with an earlier script. The current
`usaf` trainer is tested on tiny random models and was run on a 1B-parameter model for the
small comparison below. No benefit over LoRA or over random selection has been shown at full
size.

| Family | Quantize and train | What was run |
|---|---|---|
| Qwen3-MoE | Works | tiny-model test; 30B runs with the earlier script |
| Mixtral | Works | tiny-model test |
| OLMoE | Works | tiny-model test |
| DeepSeek-V3 | Works | tiny-model test, dense first layer included |
| GraniteMoe | Works | tiny-model test; 1B CPU comparison |

| Backend | Status |
|---|---|
| DirectML (AMD, Windows) | Used for the 30B reference run |
| CUDA, one GPU | Benchmarked on a Tesla T4 |
| Multi-GPU | Not supported: the training loop runs on one device |
| CPU | Works, used when DirectML is unavailable; very slow, because fp16 matrix products are slow on CPU |

## Main results

The 30B reference run: **Qwen3-30B-A3B** on one 12 GB **AMD Radeon RX 6750 XT** (DirectML,
Windows), 180 steps, `24,159,176 / 4,831,838,208` expert parameters (0.50%) plus the router.
It was made with `train.py`, which is no longer in the tree
(`git show a12a17e:train.py`).

| Metric | Value |
|---|---|
| Train loss, mean of first 10 → last 10 steps | `1.4295` → `1.1654` |
| In-domain perplexity, step 30 → 180 | `2.83` → `2.76` |
| Held-out perplexity, step 30 → 180 | `4.52` → `4.24` |
| Throughput, median | `8.80 tok/s` |
| Wall clock | `7.64 h` |
| Peak host RAM | `19.0 GB` |

The first evaluation is at step 30, not step 0, and there was no control run. Full tables,
the evaluation curve and the Tesla T4 benchmark are in
[docs/reference_run.md](docs/reference_run.md).

## Installation

Python 3.10 or newer.

```bash
pip install -e .

# AMD / Windows GPUs
pip install -e ".[dml]"
```

## Usage

```bash
# 1. Pack the expert weights in 4 bits (writes q4/experts_q4.pt)
python -m usaf.quantize --model ibm-granite/granite-3.1-1b-a400m-base --out q4

# 2. Tokenize your own text files into data.jsonl and eval.jsonl
python tools/prepare_dataset.py --model ibm-granite/granite-3.1-1b-a400m-base \
     --input corpus.txt --out data.jsonl --eval-out eval.jsonl

# 3. Train, then write a plain HuggingFace model directory
usaf --model ibm-granite/granite-3.1-1b-a400m-base --quant-path q4/experts_q4.pt \
     --dataset data.jsonl --eval-file eval.jsonl --cuda --steps 200 --export-hf out
```

**Security:** `usaf` loads models with `trust_remote_code=True`, so Python code shipped inside a
model repository can run on your machine. Only use models from sources you trust.

If you build the dataset yourself, each line is a JSON object with `input_ids` and `labels` of the same length,
exactly `--seq-len` tokens (default 512). Do not shift the labels; the trainer does it. Use
`-100` for positions that should not be scored.

```json
{"input_ids": [1, 2, 3], "labels": [1, 2, 3]}
```

`usaf --help` lists every option, including `--resume`, `--export` (4-bit), `--eval-only` and
`--generate-after`.

## Baselines

Three controls use the same data, layers, step count and perplexity metric:

```bash
# Random selection: a random set of the same size, kept for the whole run
usaf ... --selection random --seed 1

# Router only: no expert weight is trained
usaf ... --selection none

# LoRA on the experts of the same layers, rank matched to --frac; the router trains as in USAF
python tools/baseline_lora.py --model M --dataset train.jsonl --eval-file eval.jsonl --cuda
```

`python benchmarks/baselines_small.py --model <granite folder> --work <scratch folder>` runs
all four on `granite-3.1-1b-a400m-base` on CPU. Its results, raw log and caveats are in
[benchmarks/baselines_small.md](benchmarks/baselines_small.md). It is too short and too small
to rank the methods.

**Not measured:** any of these controls on a 30B model or on a GPU, and QLoRA, DoRA or full
fine-tuning at any size.

## Limitations

- No controlled comparison at full size. 82–94% of the active set was replaced at each
  reselection in the 30B run, so it does not show that the selected weights matter.
- Training is fp16 only.
- One GPU. The loop calls the layers directly, so `DataParallel` has no effect.
- `torch-directml` needs older PyTorch versions.
- The layer budget is an estimate; on out-of-memory the run restarts with fewer layers.
- `usaf/experimental/` holds code that no entry point uses, including a Vulkan implementation
  of the Qwen3 layer. The Vulkan kernels are optional and only tested against PyTorch.

## Development

```bash
pip install -e ".[dev]"
pytest                 # add -n 4 if pytest-xdist is installed
ruff check usaf/
```

End-to-end tests build tiny random models on the fly, so no download is needed. Tests for
CUDA, DirectML and Vulkan are skipped where the device is missing.

| Path | Contents |
|---|---|
| `usaf/train.py` | command line, device setup, out-of-memory retry |
| `usaf/trainer/` | layer replay, selection, reselection, training loop, evaluation, export |
| `usaf/` | model detection, expert cache, per-family forwards, quantization, optimizer |
| `tools/` | dataset preparation, LoRA baseline, refusal evaluation, LM Studio install |
| `benchmarks/` | benchmark scripts and logs |

Optional Vulkan kernels (Vulkan SDK with `glslc`, CMake 3.20+, `pybind11`):

```bash
cmake -S usaf/vulkan -B build -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE=$(which python)
cmake --build build --config Release
PYTHONPATH=build/Release python -m pytest tests/test_vulkan_kernels.py -q
```

Further reading: [optimization notes](docs/optimization.md),
[refusal-boundary experiments](docs/experiments/refusal/README.md), [changelog](CHANGELOG.md).

## License

Apache 2.0, see [LICENSE](LICENSE). Contributions require the [CLA](CLA.md).
