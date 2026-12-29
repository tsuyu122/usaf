"""What a run leaves behind: checkpoints, exported weights and sample text."""
import torch

from usaf.trainer.tokenizer import _get_tokenizer


def save_checkpoint(path, config, masters, active_idx, opt, step, losses, train_layers,
                    metric, router_params, router_opt, reselect_every):
    from usaf.checkpoint import save_sparse_checkpoint

    save_sparse_checkpoint(
        path, masters, active_idx, opt.state_dict(),
        {"model": config.model_path, "steps": config.steps, "frac": config.frac,
         "lr": config.lr_peak, "seq_len": config.seq_len, "microbatch": config.microbatch,
         "accum": config.accum, "train_from": config.train_from,
         "reselect_every": reselect_every, "save_every": config.save_every,
         "tag": config.tag},
        step, losses, list(train_layers), metric=metric,
        routers=router_params,
        router_optimizer=router_opt.state_dict() if router_opt else None,
    )


def export_merged(config, masters, active_idx):
    """--export: merge the trained values into a copy of the 4-bit experts."""
    if not config.export_path:
        return
    print(f"\nExporting merged weights to {config.export_path}...")
    from usaf.checkpoint import export_merged_weights

    # A failed export is fatal: the user asked for the file, and an exit code of
    # 0 without it would hide that.
    try:
        export_path = export_merged_weights(
            config.quant_path,
            {k: v.detach().cpu() for k, v in masters.items()},
            {k: v.cpu() for k, v in active_idx.items()},
            config.export_path,
        )
    except Exception as e:
        raise SystemExit(
            f"--export was requested but the merge failed: "
            f"{type(e).__name__}: {e}"
        ) from e
    print(f"  Exported: {export_path}")


def export_hf(config, checkpoint_path):
    """--export-hf: a plain HuggingFace model directory (fp16 experts, trained routers)."""
    if not config.export_hf_path:
        return
    from usaf.export_hf import export_hf_model

    try:
        export_hf_model(
            config.model_path, config.quant_path, checkpoint_path,
            config.export_hf_path,
        )
        print(f"  >>> HF model written: {config.export_hf_path}",
              flush=True)
    except Exception as e:
        raise SystemExit(
            f"--export-hf was requested but the export failed: "
            f"{type(e).__name__}: {e}"
        ) from e


def generate_samples(config, model, device):
    """--generate-after: greedy continuations with the trained values in place.

    A failure is reported and swallowed: generation is a demonstration and must
    not turn a finished training run into a failed one.
    """
    if not config.generate_after:
        return
    try:
        tokenizer = _get_tokenizer(config.model_path)
        if tokenizer is None:
            print("\n[generate] no tokenizer for this model, skipping",
                  flush=True)
            return
        # DataParallel does not forward generate, so sample from the unwrapped model.
        gen_model = model.module if hasattr(model, "module") else model
        gen_model.eval()
        for prompt in config.generate_after.split("||"):
            prompt = prompt.strip()
            if not prompt:
                continue
            # Wrapped the way the dataset wraps its rows, so the prompt has the
            # shape the model was trained on.
            text = (
                config.prompt_prefix + prompt + config.prompt_suffix
                if config.prompt_prefix is not None
                else prompt
            )
            inputs = tokenizer(text, return_tensors="pt").to(device)
            with torch.no_grad():
                out = gen_model.generate(
                    **inputs,
                    max_new_tokens=config.generate_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    # 0 is a real pad id, so test for None rather than falsiness.
                    pad_token_id=(
                        tokenizer.pad_token_id
                        if tokenizer.pad_token_id is not None
                        else tokenizer.eos_token_id
                    ),
                )
            new = out[0][inputs["input_ids"].shape[1]:]
            print()
            print("=" * 66)
            print(f"PROMPT: {prompt}")
            print("-" * 66)
            print(tokenizer.decode(new, skip_special_tokens=True))
            print("=" * 66, flush=True)
        gen_model.train()
    except Exception as err:  # noqa: BLE001
        print(f"\n[generate] failed: {type(err).__name__}: {err}",
              flush=True)
