"""Perplexity during training, --eval-only and --eval-report."""
import math

import torch

from usaf.train_data import _apply_resume_overlays, _restore_routers
from usaf.trainer.tokenizer import _get_tokenizer


@torch.no_grad()
def eval_perplexity(replay, samples, max_n):
    """Token-weighted perplexity over the first ``max_n`` samples.

    Returns None when there is nothing to score (no sample, or every label
    masked), so a missing measurement is never reported as a perplexity of 1.
    The frozen layers come from the cache when it holds the sample.
    """
    if not samples:
        return None
    total_loss = 0.0
    total_tok = 0
    for s in samples[:max_n]:
        ids = torch.tensor(s["input_ids"], dtype=torch.long).unsqueeze(0).to(replay.device)
        lbl = torch.tensor(s["labels"], dtype=torch.long).unsqueeze(0).to(replay.device)
        h, pos, ad, _ = replay.prelude(ids)
        h = replay.hidden_at_detach(s, ad, h, pos)
        for i in range(replay.detach_at + 1, replay.n_layers):
            h = ad.call(i, h, pos)
        n_tok = int((lbl[:, 1:] != -100).sum().item())
        if n_tok:
            total_loss += replay.head_loss(h, lbl).item() * n_tok
            total_tok += n_tok
        replay.cache.evict_all()
    if total_tok <= 0:
        return None
    return math.exp(total_loss / total_tok)


def _dataset_names(config):
    return [d.strip() for d in config.eval_datasets.split(",") if d.strip()]


def run_eval_only(config, model, cache, device, resume):
    """--eval-only: benchmark the model, with the checkpoint applied if one was given."""
    print("\n=== Eval-only mode (skipping training) ===\n")
    from usaf.eval.benchmark import BenchmarkConfig, run_benchmark
    from usaf.eval.report import save_report

    datasets = _dataset_names(config)
    tokenizer = _get_tokenizer(config.model_path)
    # A tokenizer of another model fails inside torch.embedding with a bare
    # "index out of range in self"; say what is wrong instead.
    model_vocab = getattr(getattr(model, "config", None), "vocab_size", None)
    tok_vocab = max(len(tokenizer), getattr(tokenizer, "vocab_size", 0) or 0)
    if model_vocab and tok_vocab > model_vocab:
        raise SystemExit(
            f"--eval-only: the tokenizer produces {tok_vocab} distinct "
            f"ids but {config.model_path} has an embedding table of only "
            f"{model_vocab}. These are not the same model's tokenizer."
        )
    bench = BenchmarkConfig(
        datasets=datasets,
        max_samples=config.eval_samples,
        seq_len=config.seq_len,
    )
    if resume is not None:
        _apply_resume_overlays(resume, cache)
        _restore_routers(resume, dict(
            getattr(model, "module", model).named_parameters()))
        print(f"  Applied trained weights from {resume.get('step', '?')} "
              f"steps ({len(resume['masters'])} tensors)")
    results = run_benchmark(
        model, tokenizer, device, bench,
        model_name=config.model_path,
    )
    results.print()
    if config.eval_report:
        save_report(results, config.eval_report)


def write_eval_report(config, model, device):
    """After training, benchmark the model the way --eval-only does and save the report."""
    from usaf.eval.benchmark import BenchmarkConfig, run_benchmark
    from usaf.eval.report import save_report

    datasets = _dataset_names(config)
    if not datasets:
        raise SystemExit(
            "--eval-report was given but --eval-datasets is empty; there is "
            "nothing to report on"
        )

    try:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(config.model_path)
    except Exception as e:
        raise SystemExit(
            f"--eval-report needs the tokenizer for {config.model_path}: {e}"
        )

    results = run_benchmark(
        model, tokenizer, device,
        BenchmarkConfig(
            datasets=datasets,
            max_samples=config.eval_samples,
            seq_len=config.seq_len,
        ),
        model_name=config.model_path,
    )
    results.print()
    # save_report prints the path itself.
    save_report(results, config.eval_report)
