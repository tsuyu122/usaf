# Measured 30B runs

Both runs below used **Qwen3-30B-A3B** and predate the current trainer.

## Which code produced them

The DirectML run was made by the root `train.py`, not by the `usaf` command. That script is
no longer in the tree. It is in the history:

```bash
git show a12a17e:train.py
```

`a12a17e` is the commit that added the run's log (`logs/train_final.log`), so this is the
script as it stood when the log was committed. The script stayed in the repository until it
was removed in `e7b1e21`. The current trainer (`usaf/train.py` and `usaf/trainer/`) has not
been run on a 30B model.

## DirectML reference run (RX 6750 XT, 12 GB)

Numbers are taken from [`logs/qwen3_12h_final.jsonl`](../logs/qwen3_12h_final.jsonl) and
[`logs/train_final.log`](../logs/train_final.log).

- **Model:** Qwen3-30B-A3B (180 steps, 371 train + 10 eval blocks of 512 tokens, 189,952 train tokens)
- **Active parameters:** `24,159,176 / 4,831,838,208` (`0.5000%`) + router

| Metric | Value | Notes |
|---|---|---|
| Train loss (step 1 → step 180) | `1.4316` → `0.9985` | Single steps are noisy (`min=0.5742`, `max=2.0273`) |
| Train loss (mean first 10 → last 10) | `1.4295` → `1.1654` | `-18.5%` (`-18.6%` vs step 1) |
| In-domain perplexity (step 30 → 180) | `2.83` → `2.76` | **First logged eval is at step 30, not step 0** |
| Held-out perplexity (step 30 → 180) | `4.52` → `4.24` | `-6.2%` on a separate held-out split |
| Non-finite / skipped steps | `0 / 180` | fp16 with manual loss scaling |
| Throughput (all 180 steps) | `8.80 tok/s` median (`8.47` mean) | `8.73 tok/s` mean on 174 non-eval steps (max `9.60`) |
| Non-eval step time (174 steps) | `116.8 s` median (`117.5 s` mean) | Range `106.9–145.2 s` |
| Eval step time (6 steps, every 30) | `1,136.5–1,223.7 s` each | `7,047.9 s` (`1.96 h`) total |
| Total wall clock | `7.64 h` (`27,487.6 s`) | `7.8 h` end-to-end including startup (`train_final.log`) |
| Peak RAM | `19.0 GB` | Median `14.8 GB` |

### Wrong summary lines in the log

The last lines of `logs/train_final.log` read `Eval ppl: 2.83 -> 1.00` and
`HELD-OUT ppl: 4.52 -> 1.00`. Both final values are wrong. The evaluation at step 180 in the
same log, and in the JSONL, is the real result: in-domain **2.76**, held-out **4.24**.
`1.00` is the placeholder the old script used for a final evaluation it had skipped. The
current trainer prints no such summary, and `tests/test_eval_nothing_scored.py` checks that
an evaluation with nothing to score is reported as missing rather than as a number.

### RigL reselection passes

| Step | Duration | Kept / 24,159,176 | Turnover |
|---|---|---|---|
| 50 | `214 s` | `1,915,870` | `92.1%` |
| 100 | `218 s` | `1,364,238` | `94.4%` |
| 150 | `219 s` | `4,316,618` | `82.1%` |

82–94% of the active set is replaced at each pass. Without a random-selection control on the
same model and GPU, this run cannot separate the benefit of gradient-based selection from that
of training the router plus an arbitrary sparse set of weights.

### Evaluation curve

Logged every 30 steps in `logs/qwen3_12h_final.jsonl`:

| Step | Eval loss | In-domain PPL | Held-out loss | Held-out PPL |
|---|---|---|---|---|
| 30 | `1.0395` | `2.83` | `1.5088` | `4.52` |
| 60 | `1.0334` | `2.81` | `1.4811` | `4.40` |
| 90 | `1.0264` | `2.79` | `1.4557` | `4.29` |
| 120 | `1.0187` | `2.77` | `1.4504` | `4.26` |
| 150 | `1.0201` | `2.77` | `1.4567` | `4.29` |
| 180 | `1.0169` | `2.76` | `1.4455` | `4.24` |

## CUDA benchmark (one NVIDIA Tesla T4, Kaggle)

A separate short benchmark on a Tesla T4 (16 GB), logged in
[`benchmarks/cuda_t4.md`](../benchmarks/cuda_t4.md) and
[`benchmarks/cuda_t4_run.log`](../benchmarks/cuda_t4_run.log):

- **Config:** Qwen3-30B-A3B, 4 trainable layers (44–47), `FRAC=0.5%` (`12,079,588` active parameters), `seq_len=256`, 4-sample overfit pool (20 steps)
- **Results:** `4.5 tok/s` (`56.8 s/step`), `8.0 GB` VRAM peak, `15.8 GB` host RAM peak, `0 / 20` skipped, probe loss `1.6807 → 1.1895`
