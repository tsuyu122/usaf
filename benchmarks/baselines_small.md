# USAF, its controls and LoRA: a small CPU comparison

A smoke-sized comparison: one seed, 40 steps, 4 trainable layers of a 1B-parameter model.
**It checks that the four arms run and start from the same point. It is too small to rank
them.** Raw output: [baselines_small_run.log](baselines_small_run.log).

## Setup

| | |
|---|---|
| Model | `ibm-granite/granite-3.1-1b-a400m-base` |
| Machine | Intel Core i5-12400F, CPU only, other jobs running at the same time |
| Software | Python 3.11.9, torch 2.16.0+cpu, transformers 5.27.1 |
| Data | Python standard library source: 120 training blocks and 16 evaluation blocks of 128 tokens, from different modules |
| Training | 40 steps, 2 blocks per step (80 blocks seen), layers 20–23, lr 2e-4, seed 0 |
| Selection | 0.5% of the expert weights of those layers (1,006,632); USAF reselects at steps 15 and 30 |
| LoRA | 1,179,648 parameters (0.586%), the closest rank-based size, on the experts of the same layers |

## Result

Perplexity on the 16 evaluation blocks (lower is better):

| Arm | Command | Step 0 | Step 20 | Step 40 | Wall time |
|---|---|---|---|---|---|
| USAF (top-k with reselection) | `--selection importance` | 9.9146 | 9.8200 | 9.7044 | 399 s |
| Random set | `--selection random` | 9.9146 | 9.8753 | 9.8663 | 313 s |
| Router only | `--selection none` | 9.9146 | 9.9073 | 9.9067 | 271 s |
| LoRA | `tools/baseline_lora.py` | 9.9115 | 9.7308 | 9.6595 | 188 s |

No arm skipped a step.

## Reading it

- **LoRA ended lowest** (9.66), ahead of USAF (9.70), with 17% more trainable parameters.
- USAF ended below the random set (9.87) and the router alone (9.91).
- The differences are small and there is one seed, so the order could change with another
  seed, more steps or other data.
- The three USAF arms start from identical perplexity, and LoRA, which runs the stock
  `transformers` forward, starts within 0.004 of them. The hand-written layer replay agrees
  with the reference model here.

## Differences from a normal run

- **fp32 matrix products.** The trainer is fp16 only, and fp16 matrix products in the backward
  pass are hundreds of times slower than fp32 on this CPU. The script therefore makes
  `F.linear` compute in fp32 and return fp16 for the three USAF arms. Weights, updates and
  checkpoints are unchanged in type. This is not how `usaf` runs on its own.
- **Quantized start for LoRA.** LoRA runs on a copy of the model whose experts went through
  the same 4-bit quantization and whose other weights are rounded to fp16, computed in fp32.
- **Different optimizers**, as in the tools themselves: `SparseAdam` for USAF, AdamW for LoRA.
- **Wall times** are not a speed comparison: the machine was shared, the arms do different
  work (frozen-layer cache, importance passes) and LoRA uses fp32 throughout.

## Reproducing

```bash
hf download ibm-granite/granite-3.1-1b-a400m-base --local-dir granite   # about 2.7 GB
pip install -e .
python benchmarks/baselines_small.py --model granite --work work
```

The evaluation data depends on the Python version, because it is the interpreter's own
standard library.

## Not measured

QLoRA, DoRA, full fine-tuning, more than one seed, a GPU, and any model larger than 1B.
