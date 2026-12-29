"""USAF: Ultra Sparse Adaptive Fine-Tuning - training command line.

Supports the MoE families listed in the README; the architecture is detected
from the model. The run itself lives in ``usaf.trainer``.

Usage:
    usaf --model Qwen/Qwen3-30B-A3B --dataset data/train.jsonl
    python -m usaf.train --help
"""
import argparse
import gc
import random
import sys
from dataclasses import dataclass

import torch

from usaf.expert_loading import (  # noqa: F401  (re-exported)
    _expert_module_names,
    _expert_modules_by_name,
    _expert_shapes,
    _install_expert_hooks,
    _layer_is_trainable,
    _load_model,
    _resolve_module_name,
    _weights_to_load,
    materialize_meta_tensors,
)
from usaf.layer_replay import (  # noqa: F401  (re-exported)
    _DecoderAdapter,
    _rebuild_inv_freq,
    cache_source_key,
    embedding_scale,
    logits_scaling,
    scaled_embedding,
    scaled_logits,
)
from usaf.train_data import (  # noqa: F401  (re-exported)
    _apply_resume_overlays,
    _check_resume_path,
    _load_dataset,
    _load_eval_file,
    _resolve_quant_path,
    _restore_routers,
    _validate_quant_weights,
)
from usaf.trainer.evaluation import write_eval_report
from usaf.trainer.loop import router_learning_rate  # noqa: F401  (re-exported)
from usaf.trainer.run import load_and_run


def build_parser():
    p = argparse.ArgumentParser(description="USAF: Ultra Sparse Adaptive Fine-Tuning")

    p.add_argument("--model", type=str, required=True,
                   help="HuggingFace model ID or local path")
    p.add_argument("--dataset", type=str, required=True,
                   help="Path to JSONL dataset file")

    p.add_argument("--quant-path", type=str, default="",
                   help="Path to q4 experts file. Auto-detected if empty.")

    p.add_argument("--steps", type=int, default=180)
    p.add_argument("--epochs", type=float, default=0,
                   help="If >0, overrides --steps based on dataset size")
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--microbatch", type=int, default=2)
    p.add_argument("--accum", type=int, default=1)

    p.add_argument("--frac", type=float, default=0.005)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--wd", type=float, default=0.005)
    p.add_argument("--router-lr", type=float, default=0.0,
                   help="LR for the router gates. 0 means LR * 0.01. "
                        "The router is a softmax over 32 experts whose "
                        "weights are ~0.006; an SGD step at the expert "
                        "LR is 50x the weight itself, so 900 of them "
                        "saturate the routing and the model answers in "
                        "noise. Measured: rms 0.0057 -> 0.9041.")
    p.add_argument("--train-from", type=int, default=0,
                   help="First trainable layer (0=auto)")
    p.add_argument("--reselect-every", type=int, default=50)
    p.add_argument("--generate-after", type=str, default="",
                   help="Generate from this prompt after training ("" to skip); use || to separate several")
    p.add_argument("--generate-tokens", type=int, default=48)
    p.add_argument("--prompt-prefix", type=str, default="")
    p.add_argument(
        "--prompt-suffix",
        type=str,
        default="",
        help=(
            "Wrap each --generate-after prompt as prefix+prompt+suffix, so the "
            "generation prompt has the shape the dataset gave it. Empty means "
            "the prompt is used verbatim."
        ),
    )

    p.add_argument("--no-frozen-cache", action="store_true")
    p.add_argument("--no-resident", action="store_true")
    p.add_argument("--frozen-cache-n", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=15)
    p.add_argument("--selection", choices=["importance", "random", "none"],
                   default="importance",
                   help="How the active weights are chosen. random is the "
                        "control for an experiment: same count, no reselection; "
                        "none trains the router alone")
    p.add_argument("--seed", type=int, default=0,
                   help="Seed of the data order and of the random selection")
    p.add_argument("--eval-file", type=str, default="",
                   help="JSONL used for --eval-every, all of it, instead of "
                        "the few samples split off the dataset")
    p.add_argument("--reselect-drop", type=float, default=0.1,
                   help="Share of the active set swapped at each reselection")
    p.add_argument("--importance-samples", type=int, default=8,
                   help="Samples whose gradients are summed to rank weights")

    p.add_argument("--cuda", action="store_true", default=None)
    p.add_argument("--no-cuda", action="store_true", default=None)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--no-multi-gpu", action="store_true")

    p.add_argument("--tag", type=str, default="")
    p.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    p.add_argument("--log-dir", type=str, default="logs")

    p.add_argument("--resume", type=str, default="",
                   help="Path to sparse checkpoint to resume from")
    p.add_argument("--save-every", type=int, default=50,
                   help="Save checkpoint every N steps (0=no mid-training saves)")
    p.add_argument("--export", type=str, default="",
                   help="Export merged weights path (e.g. experts_finetuned_q4.pt)")
    p.add_argument("--export-hf", type=str, default="",
                   help="Write a plain HuggingFace model directory here, for "
                        "running the result outside this project. The experts "
                        "come back to fp16 and the trained routers replace "
                        "the originals; --export writes the 4-bit payload "
                        "instead, which resumes but is not a model.")

    p.add_argument("--eval-only", action="store_true",
                   help="Skip training, only evaluate model/checkpoint")
    p.add_argument("--eval-datasets", type=str, default="synthetic-cpp",
                   help="Comma-separated list of eval datasets")
    p.add_argument("--eval-samples", type=int, default=64,
                   help="Max samples per eval dataset")
    p.add_argument("--eval-report", type=str, default="",
                   help="Path to save eval report JSON")
    p.add_argument("--dtype", type=str, default="auto",
                   choices=["auto", "fp16", "bf16", "fp32"],
                   help="Weight and activation precision. "
                        "auto picks bf16 on CUDA hardware that has it, "
                        "fp16 on older CUDA and DirectML, fp32 on CPU")

    return p


@dataclass
class TrainConfig:
    model_path: str
    dataset_path: str
    quant_path: str = ""
    steps: int = 180
    epochs: float = 0
    seq_len: int = 512
    microbatch: int = 2
    accum: int = 1
    frac: float = 0.005
    lr_peak: float = 2e-4
    weight_decay: float = 0.005
    # 0 means a hundredth of lr_peak, see router_learning_rate.
    router_lr: float = 0.0
    train_from: int = 0
    reselect_every: int = 50
    reselect_drop: float = 0.1
    selection: str = "importance"
    seed: int = 0
    eval_file: str = ""
    importance_samples: int = 8
    generate_after: str = ""
    generate_tokens: int = 48
    # Wraps generation prompts the way the dataset wraps its user lines; None means verbatim.
    prompt_prefix: str | None = None
    prompt_suffix: str = ""
    use_frozen_cache: bool = True
    frozen_cache_n: int = 0
    use_resident: bool = True
    eval_every: int = 15
    use_cuda: bool | None = None
    use_amp: bool = True
    use_multi_gpu: bool = True
    tag: str = ""
    checkpoint_dir: str = "checkpoints"
    log_dir: str = "logs"
    resume_path: str = ""
    save_every: int = 50
    export_path: str = ""
    export_hf_path: str = ""
    eval_only: bool = False
    eval_datasets: str = "synthetic-cpp"
    eval_samples: int = 64
    eval_report: str = ""
    dtype: str = "auto"


def parse_args(args=None) -> TrainConfig:
    p = build_parser()
    ns = p.parse_args(args)

    use_cuda = ns.cuda
    if use_cuda is None and ns.no_cuda:
        use_cuda = False
    if use_cuda is None:
        use_cuda = torch.cuda.is_available()

    return TrainConfig(
        model_path=ns.model,
        dataset_path=ns.dataset,
        quant_path=ns.quant_path,
        steps=ns.steps,
        epochs=ns.epochs,
        seq_len=ns.seq_len,
        microbatch=ns.microbatch,
        accum=ns.accum,
        prompt_prefix=ns.prompt_prefix or None,
        prompt_suffix=ns.prompt_suffix,
        frac=ns.frac,
        lr_peak=ns.lr,
        weight_decay=ns.wd,
        router_lr=ns.router_lr,
        train_from=ns.train_from,
        reselect_every=ns.reselect_every,
        reselect_drop=ns.reselect_drop,
        eval_file=ns.eval_file,
        seed=ns.seed,
        selection=ns.selection,
        importance_samples=ns.importance_samples,
        generate_after=ns.generate_after,
        generate_tokens=ns.generate_tokens,
        use_frozen_cache=not ns.no_frozen_cache,
        frozen_cache_n=ns.frozen_cache_n,
        use_resident=not ns.no_resident,
        eval_every=ns.eval_every,
        use_cuda=use_cuda,
        use_amp=not ns.no_amp,
        use_multi_gpu=not ns.no_multi_gpu,
        tag=ns.tag,
        checkpoint_dir=ns.checkpoint_dir,
        log_dir=ns.log_dir,
        resume_path=ns.resume,
        save_every=ns.save_every,
        export_path=ns.export,
        export_hf_path=ns.export_hf,
        eval_only=ns.eval_only,
        eval_datasets=ns.eval_datasets,
        eval_samples=ns.eval_samples,
        eval_report=ns.eval_report,
        dtype=ns.dtype,
    )


def setup_device(config: TrainConfig) -> tuple[torch.device, int, object]:
    """Configure device, AMP scaler, and multi-gPU."""
    # These forward patches route the sparse expert gradients into the capture
    # store. Without them sparse training silently does nothing. Each family needs
    # its own, because the expert container and the router API differ.
    from usaf.granite_dml import patch_granite_for_dml
    from usaf.mixtral_dml import patch_deepseek_v3_experts, patch_mixtral_for_dml
    from usaf.olmoe_dml import patch_olmoe_for_dml
    from usaf.qwen3moe_dml import patch_qwen3moe_for_dml
    from usaf.zaya_dml import patch_zaya_for_dml

    patch_qwen3moe_for_dml()
    patch_olmoe_for_dml()
    patch_mixtral_for_dml()
    patch_deepseek_v3_experts()
    # ZayaExperts does not inherit from Qwen3MoeExperts, so it needs its own.
    patch_zaya_for_dml()
    patch_granite_for_dml()

    if config.use_cuda:
        if not torch.cuda.is_available():
            raise SystemExit(
                "--cuda was requested but torch reports no CUDA device.\n"
                f"  torch {torch.__version__} sees {torch.cuda.device_count()} GPUs.\n"
                "  Drop --cuda to use DirectML or the CPU."
            )
        device = torch.device("cuda")
        n_gpus = torch.cuda.device_count()

        for i in range(n_gpus):
            p = torch.cuda.get_device_properties(i)
            print(f"  GPU {i}: {p.name} ({p.total_memory/1e9:.1f}GB)")

        # No GradScaler: gradients are captured into a custom store, not into
        # param.grad, so the training loop scales the loss by hand.
        scaler = None
        if config.use_amp:
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            print("  AMP (manual loss scaling) + cuDNN benchmark + TF32 enabled")
    else:
        # DirectML is the fallback without CUDA. has_dml() imports it through a guarded
        # loader: a mismatched build can kill the interpreter instead of raising.
        device = torch.device("cpu")
        try:
            from usaf.utils import get_dml_device, has_dml

            if has_dml():
                import torch_directml_native

                torch_directml_native.disable_tiled_resources(True)
                device = get_dml_device()
        except Exception:  # noqa: BLE001 - never fatal, fall back to CPU
            device = torch.device("cpu")
        n_gpus = 1
        scaler = None

    return device, n_gpus, scaler


def _memory_report(device) -> str:
    """What the device held when it ran out, to tell whether fewer layers can help."""
    try:
        if device.type == "cuda":
            free_b, total_b = torch.cuda.mem_get_info(device)
            used = (total_b - free_b) / 1e9
            peak = torch.cuda.max_memory_allocated(device) / 1e9
            held = torch.cuda.max_memory_reserved(device) / 1e9
            return (
                f"; card {used:.2f} GB of {total_b / 1e9:.2f} in use, "
                f"peak allocated {peak:.2f} GB, peak reserved {held:.2f} GB"
            )
        if device.type == "cpu":
            return "; host RAM in use"
    except Exception:
        return ""
    return ""


def main(args=None):
    config = parse_args(args)

    print("=" * 60)
    print("USAF — Ultra Sparse Adaptive Fine-Tuning")
    print("=" * 60)

    print(f"\nModel: {config.model_path}")
    from usaf.model_factory import detect_model, get_trainable_layers

    vram = torch.cuda.get_device_properties(0).total_memory/1e9 if torch.cuda.is_available() else 0
    moe_cfg = detect_model(config.model_path, vram_gb=vram)

    if not moe_cfg.is_moe:
        print("Error: Model is not a Mixture-of-Experts architecture.")
        print("USAF only supports MoE models (Qwen3-MoE, Mixtral, DeepSeek-MoE, OLMoE, etc.)")
        sys.exit(1)

    print(f"Architecture: {moe_cfg.num_layers} layers, H={moe_cfg.hidden_size}, "
          f"heads={moe_cfg.num_attention_heads}/{moe_cfg.num_key_value_heads}")
    print(f"MoE: {moe_cfg.num_experts} experts, {moe_cfg.num_experts_per_tok} active, "
          f"intermediate={moe_cfg.expert_intermediate}")

    train_layers = get_trainable_layers(moe_cfg, config.train_from)
    print(f"Trainable: {len(train_layers)} layers "
          f"({min(train_layers) if train_layers else 0}-{max(train_layers) if train_layers else 0})")
    print(f"Param naming: {moe_cfg.expert_prefix} -> {moe_cfg.expert_param_names}")
    print(f"Router: {moe_cfg.router_path}")

    # Announce the device that came back, not the flag that was asked for.
    device, n_gpus, _ = setup_device(config)
    if device.type == "cuda":
        backend = "CUDA"
    elif device.type == "privateuseone":
        backend = "DirectML"
    else:
        backend = device.type.upper()
    if not config.use_cuda and backend == "CPU":
        print("\nBackend: CPU (DirectML was tried and is not available here)")
    else:
        print(f"\nBackend: {backend}")

    if config.use_multi_gpu and n_gpus > 1 and config.use_cuda:
        # The loop calls layers one at a time, so DataParallel's forward never runs
        # and a second GPU stays idle. Using it would need layer sharding.
        print(f"GPUs visible: {n_gpus} - forward on device 0 only, "
              f"the sparse path bypasses DataParallel")
    else:
        print("GPUs used: 1")

    print(f"\nDataset: {config.dataset_path}")
    train_samples, eval_samples, _ = _load_dataset(
        config.dataset_path, config.seq_len)
    if config.seed:  # another data order; seed 0 keeps the dataset's own
        random.Random(config.seed).shuffle(train_samples)
    if config.eval_file:
        eval_samples = _load_eval_file(config.eval_file, config.seq_len)
        print(f"  Evaluation: {len(eval_samples)} samples from {config.eval_file}")

    if config.epochs > 0:
        eff_batch = config.microbatch * config.accum
        tokens_per_epoch = len(train_samples) * config.seq_len
        config.steps = max(1, int(config.epochs * tokens_per_epoch / (eff_batch * config.seq_len)))

    eff_batch = config.microbatch * config.accum
    print(f"Steps: {config.steps}, Batch: {config.microbatch}x{config.accum}={eff_batch}")
    print(f"Tokens: {config.steps * eff_batch * config.seq_len:,}")

    # Pass the whole model path: the experts are resolved beside the model directory.
    config.quant_path = _resolve_quant_path(
        config.quant_path, config.model_path
    )
    print(f"Q4 weights: {config.quant_path}")

    # The layer budget is an estimate. On OOM, retry with three quarters of the layers
    # (the frozen cache is rebuilt); at one layer, give up.
    layers_now = list(train_layers)
    model = None
    attempt_sizes: list[int] = []
    why = ""
    for _ in range(5):
        attempt_sizes.append(len(layers_now))
        try:
            model = load_and_run(config, moe_cfg, device, n_gpus, layers_now,
                                 train_samples, eval_samples)
            break
        except torch.OutOfMemoryError as oom:
            why = str(oom).splitlines()[0] if oom.args else ""
            why += _memory_report(device)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if len(layers_now) <= 1:
                raise SystemExit(
                    f"Out of memory with a single trainable layer "
                    f"({why}); the model does not fit this GPU at all."
                )
            keep = max(1, int(len(layers_now) * 0.75))
            print(f"\nOut of memory with {len(layers_now)} trainable layers. "
                  f"Retrying with the top {keep}.", flush=True)
            layers_now = layers_now[-keep:]
    if model is None:
        # Fewer layers did not help, so the peak is not in the trainable ones.
        raise SystemExit(
            "Out of memory on every attempt, with the layer count going "
            f"{attempt_sizes} and ending at {len(layers_now)}. "
            f"Last error: {why}"
        )

    # A training run gets the report here, right after the weights are produced.
    if config.eval_report:
        write_eval_report(config, model, device)

    return model


if __name__ == "__main__":
    main()
