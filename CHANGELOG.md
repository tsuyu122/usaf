# Changelog

## Unreleased

- `tools/prepare_dataset.py` turns plain text files into the tokenized JSONL the trainer reads.
- The README warns that models are loaded with `trust_remote_code=True`.

## 1.0.0-alpha.1 - 2026-12-30

First tagged version of the research prototype.

### What it contains

- `usaf`: sparse fine-tuning of MoE expert weights with router training and RigL-style
  reselection, for Qwen3-MoE, Mixtral, OLMoE, DeepSeek-V3 and GraniteMoe.
- `usaf.quantize` (4-bit experts), checkpoint resume, 4-bit export and plain HuggingFace
  export.
- Controls: `--selection random`, `--selection none` and a LoRA baseline
  (`tools/baseline_lora.py`).

### Fixed

- The trainer now puts the model in eval mode. Models built with `from_config` start in
  training mode, so with `attention_dropout` set (GraniteMoe: 0.1) the frozen cache, the
  gradients and the evaluation perplexity were computed with random dropout. Qwen3-MoE
  configs default to 0.

### Changes in this cleanup

- The training loop moved from `usaf/train.py` into the `usaf/trainer/` package. The command
  line and its results are unchanged by the move; a few log messages that were in Portuguese are now in
  English.
- Modules that no entry point uses moved to `usaf/experimental/`: `batched_experts`,
  `qwen3_layer_vk`, `vk_layer`, `qwen3_setup` and `demo_data`. Code that imported them needs
  the new path.
- Refusal experiment notes translated to English, under `docs/experiments/refusal/`.
- README rewritten; measured 30B runs moved to `docs/reference_run.md`.
- A small CPU comparison of USAF, its controls and LoRA in `benchmarks/baselines_small.md`.

### Known limitations

- No controlled comparison at full size. The 30B run was made with an earlier script
  (`git show a12a17e:train.py`), not with the `usaf` command.
- fp16 only; one GPU; CPU training is very slow.
