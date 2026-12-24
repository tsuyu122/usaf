"""USAF: Ultra Sparse Adaptive Fine-Tuning - Universal Training CLI.

Supports any MoE model from HuggingFace. Auto-detects architecture and configures training.

Usage:
    usaf train --model Qwen/Qwen3-30B-A3B --dataset data/train.jsonl
    usaf train --model deepseek-ai/DeepSeek-MoE-16B --dataset data.jsonl --steps 360
    python -m usaf.train --help
"""
import argparse
import gc
import json
import math
import os
import random
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

import psutil
import torch
import torch.nn as nn

from usaf.model_factory import _loaded_router_name
from usaf.place import _clear, _place
from usaf.utils import resolve_dtype
from usaf.train_data import (  # noqa: F401  (re-exported)
    _apply_resume_overlays,
    _check_resume_path,
    _load_dataset,
    _load_eval_file,
    _resolve_quant_path,
    _restore_routers,
    _validate_quant_weights,
)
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


def router_learning_rate(lr_peak: float, router_lr: float) -> float:
    """The rate the router gates move at, given the rate the experts move at.

    The router is not an expert weight. Its entries are two orders of magnitude
    below one, they feed a softmax over 32 experts, and a step at the expert rate
    is fifty times the weight itself. A run of nine hundred of them grew a real
    gate from rms 0.0057 to 0.9041 - 158x - and the model then answered in noise
    while its training loss fell to 0.001, because the softmax of a huge gate
    still sums to one and the loss had nothing to complain about. Measured
    damage, not a guess: the run that did it is the one whose router this reads

    back out of.

    A hundredth is the difference between tuning a gate and replacing it.

    ``0`` means a hundredth of the expert rate, which is what a run gets that
    does not ask for anything specific.
    """
    return router_lr if router_lr > 0 else lr_peak * 0.01



def ram() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / 1024**3


def _get_tokenizer(model_path: str | None = None):
    """Return a tokenizer for ``model_path``, or None if there is none.

    This used to return a global set by _set_tokenizer(), which in turn was
    only ever fed from ``model.tokenizer``. Models are built here with
    ``from_config`` and carry no tokenizer attribute at all, so the global
    was always None and --eval-only died with a bare
    "'NoneType' object is not callable" from deep inside perplexity.py.
    """
    tok = getattr(_get_tokenizer, "_instance", None)
    if tok is not None:
        return tok
    if not model_path:
        return None
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    except Exception as e:
        print(f"  [warn] no tokenizer for {model_path}: {type(e).__name__}")
        return None
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token
    _set_tokenizer(tok)
    return tok


def _set_tokenizer(tok):
    _get_tokenizer._instance = tok


def _set_model(model):
    _set_tokenizer(getattr(model, "tokenizer", None))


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
    # The router gates are not expert weights: their entries are ~0.006 and they
    # feed a softmax over 32 experts. 0 means a hundredth of lr_peak, which is
    # what router_learning_rate turns it into.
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
    # Wrap generation prompts the way the dataset wraps its user lines. None
    # means "use the prompt verbatim", which is the old behaviour and is right
    # for a model trained on bare text.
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
    # Install the dense-masked MoE forward patches. These are what route the
    # sparse expert gradients into the capture store: without them the native
    # forward never calls _grad_capture and sparse training silently does
    # nothing. Each family gets its own patch because the expert container
    # class and the router API differ, even though from transformers>=4.53
    # they all share the fused gate_up_proj/down_proj layout.
    from usaf.granite_dml import patch_granite_for_dml
    from usaf.mixtral_dml import patch_deepseek_v3_experts, patch_mixtral_for_dml
    from usaf.olmoe_dml import patch_olmoe_for_dml
    from usaf.qwen3moe_dml import patch_qwen3moe_for_dml
    from usaf.zaya_dml import patch_zaya_for_dml

    patch_qwen3moe_for_dml()
    patch_olmoe_for_dml()
    patch_mixtral_for_dml()
    patch_deepseek_v3_experts()
    # ZAYA defines its own ZayaExperts, with no inheritance from Qwen3MoeExperts,
    # so the three patches above do not reach it. Without this the sparse capture
    # never fires, select() returns nothing, and the run trains only the
    # non-expert parameters with the loss falling throughout.
    patch_zaya_for_dml()
    patch_granite_for_dml()

    if config.use_cuda:
        # An assert, not a check: python -O strips asserts entirely, so under -O
        # this silently fell through to building a CUDA device on a machine
        # with no CUDA, and the failure arrived later as a shape error inside
        # the model. It also printed "Backend: CUDA" before dying, so the last
        # thing on screen claimed a backend that was never used.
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

        # NOTE: deliberately no torch.cuda.amp.GradScaler. The sparse-gradient
        # path captures grads into a custom store via module hooks, not into
        # param.grad, so GradScaler.unscale_/step/update would never run and its
        # fixed 65536 scale factor would leak into the captured gradients. Manual
        # loss scaling (loss*loss_scale before backward, divided by
        # loss_scale*ACCUM in the step loop) is used instead - the same scheme
        # the working DirectML path in the root train.py uses.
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


def main(args=None):
    config = parse_args(args)

    print("=" * 60)
    print("USAF — Ultra Sparse Adaptive Fine-Tuning")
    print("=" * 60)

    print(f"\nModel: {config.model_path}")
    from usaf.model_factory import detect_model, get_param_patterns, get_trainable_layers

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

    # Announce only after setup_device, and name the device that came back,
    # not the flag that was asked for.
    device, n_gpus, scaler = setup_device(config)
    _t = device.type
    if _t == "cuda":
        _backend = "CUDA"
    elif _t == "privateuseone":
        _backend = "DirectML"
    else:
        _backend = _t.upper()
    if not config.use_cuda and _backend == "CPU":
        print("\nBackend: CPU (DirectML was tried and is not available here)")
    else:
        print(f"\nBackend: {_backend}")

    if config.use_multi_gpu and n_gpus > 1 and config.use_cuda:
        # No DataParallel here: the loop calls layers one at a time, so the wrapper's
        # forward never runs and a second GPU would sit idle. Splitting needs layer sharding.
        print(f"GPUs visible: {n_gpus} - forward on device 0 only, "
              f"the sparse path bypasses DataParallel")
    else:
        print("GPUs used: 1")

    print(f"\nDataset: {config.dataset_path}")
    train_samples, eval_samples, heldout_samples = _load_dataset(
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
    def _memory_report(dev):
        """What the device held when it ran out, in one line.

        An out-of-memory retry only helps when the trainable layers were what
        filled the card. When they are not, the retry shrinks the model, fails
        again for exactly the same reason, and the run ends reporting that no
        memory error explained it while every single attempt was one. These
        numbers are the difference between those two cases being told apart.
        """
        try:
            if dev.type == "cuda":
                free_b, total_b = torch.cuda.mem_get_info(dev)
                used = (total_b - free_b) / 1e9
                peak = torch.cuda.max_memory_allocated(dev) / 1e9
                held = torch.cuda.max_memory_reserved(dev) / 1e9
                return (
                    f"; card {used:.2f} GB of {total_b / 1e9:.2f} in use, "
                    f"peak allocated {peak:.2f} GB, peak reserved {held:.2f} GB"
                )
            if dev.type == "cpu":
                return "; host RAM in use"
        except Exception:
            return ""
        return ""

    def _load_and_run(_layers):
        print(f"\nLoading model... (trainable: {len(_layers)} layers)")
        _model, _cache, _q_dict, _wf, _st, _router, _model_cfg = _load_model(
            config, moe_cfg, device, _layers)

        if config.use_multi_gpu and n_gpus > 1 and config.use_cuda:
            _model = nn.DataParallel(_model)

        _patterns = get_param_patterns(moe_cfg)
        _train_names = []
        for _li in sorted(_layers):
            _train_names.extend(_patterns.get(_li, []))  # dense layers have none

        def _q_shape(fn):
            e = _q_dict[fn]
            if isinstance(e, dict):
                return tuple(e["shape"])
            return tuple(e[3])

        _shapes = {fn: _q_shape(fn) for fn in _train_names}

        _base = _model.module if hasattr(_model, 'module') else _model
        if hasattr(_base, 'model') and hasattr(_base.model, 'layers'):
            _transformer = _base.model
        elif hasattr(_base, 'transformer') and hasattr(_base.transformer, 'layers'):
            _transformer = _base.transformer
        else:
            raise RuntimeError(
                "Cannot find transformer layers in model. Expected .model.layers"
                " or .transformer.layers")

        _layers_mod = _transformer.layers
        _embed = _transformer.embed_tokens
        _rotary = _transformer.rotary_emb
        _norm_fn = _transformer.norm
        _lm_head = _base.lm_head

        _resume = None
        _rpath = _check_resume_path(config.resume_path)
        if _rpath:
            print(f"Resuming from checkpoint: {_rpath}")
            from usaf.checkpoint import load_sparse_checkpoint
            _resume = load_sparse_checkpoint(_rpath)
            print(f"  Resumed at step {_resume.get('step', 0)}, "
                  f"{len(_resume.get('losses', []))} logged losses")

        print("\nStarting training...")
        print(f"  Sparsity: {config.frac*100:.1f}%")
        print(f"  RigL: every {config.reselect_every} steps")
        _eval_cfg = None
        if config.eval_only:
            print("\n=== Eval-only mode (skipping training) ===\n")
            from usaf.eval.benchmark import BenchmarkConfig, run_benchmark
            from usaf.eval.report import save_report

            _ds_list = [d.strip()
                        for d in config.eval_datasets.split(",") if d.strip()]
            tokenizer = _get_tokenizer(config.model_path)
            # torch.embedding with a bare "index out of range in self".
            _mv = getattr(getattr(_model, "config", None), "vocab_size", None)
            _tv = max(len(tokenizer), getattr(tokenizer, "vocab_size", 0) or 0)
            if _mv and _tv > _mv:
                raise SystemExit(
                    f"--eval-only: the tokenizer produces {_tv} distinct "
                    f"ids but {config.model_path} has an embedding table of only "
                    f"{_mv}. These are not the same model's tokenizer."
                )
            _eval_cfg = BenchmarkConfig(
                datasets=_ds_list,
                max_samples=config.eval_samples,
                seq_len=config.seq_len,
            )
            if _resume is not None:
                _apply_resume_overlays(_resume, _cache)
                _restore_routers(_resume, dict(
                    getattr(_model, "module", _model).named_parameters()))
                print(f"  Applied trained weights from {_resume.get('step', '?')} "
                      f"steps ({len(_resume['masters'])} tensors)")
            results = run_benchmark(
                _model, tokenizer, device, _eval_cfg,
                model_name=config.model_path,
            )
            results.print()
            if config.eval_report:
                save_report(results, config.eval_report)
            return _model

        _run_training(config, moe_cfg, _model, _cache, _q_dict, device, scaler,
                      train_samples, eval_samples, heldout_samples,
                      _train_names, _shapes, _layers,
                      _layers_mod, _embed, _rotary, _norm_fn, _lm_head,
                      router_params=_router,
                      model_cfg=_model_cfg,
                      resume_ckpt=_resume)
        return _model

    _layers_now = list(train_layers)
    model = None
    _attempt_sizes: list[int] = []
    _why = ""
    for _attempt in range(1, 6):
        _attempt_sizes.append(len(_layers_now))
        try:
            model = _load_and_run(_layers_now)
            break
        except torch.OutOfMemoryError as _oom:
            _why = str(_oom).splitlines()[0] if _oom.args else ""
            # What the card actually held when it gave up. Retrying with fewer
            # layers only helps if the trainable layers were what filled it, and
            # on a model where they are not, four retries at a few milliseconds
            # apart is a way of learning nothing: the run shrinks to a handful of
            # layers, still fails for the same reason, and reports that no memory
            # error explained it while every attempt was one. The numbers say
            # which side failed.
            _mem = _memory_report(device)
            if _mem:
                _why = _why + _mem
            # Model, cache and q_dict are locals of _load_and_run, so gc.collect() is enough.
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if len(_layers_now) <= 1:
                raise SystemExit(
                    f"Out of memory with a single trainable layer "
                    f"({_why}); the model does not fit this GPU at all."
                )
            _keep = max(1, int(len(_layers_now) * 0.75))
            print(f"\nOut of memory with {len(_layers_now)} trainable layers. "
                  f"Retrying with the top {_keep}.", flush=True)
            _layers_now = _layers_now[-_keep:]
    if model is None:
        # Every attempt above raised OutOfMemoryError, so saying no memory error
        # explained it denies the only thing that is known. The first attempt
        # failed for whatever reason, and every later one failed with less model
        # in it and no better outcome, which is the signature of a peak that the
        # trainable layers are not responsible for.
        raise SystemExit(
            "Out of memory on every attempt, with the layer count going "
            f"{_attempt_sizes} and ending at {len(_layers_now)}. "
            f"Last error: {_why}"
        )

    # --eval-report only ever did anything together with --eval-only, so a
    # training run accepted it, stored it, and wrote no report - the run that
    # actually produced the weights was the one that could not report on them.
    # Right after training is the only moment the report is worth writing.
    if config.eval_report:
        _write_eval_report(config, model, device)

    return model


def _write_eval_report(config, model, device):
    """Benchmark the model the way --eval-only does and save the report."""
    from usaf.eval.benchmark import BenchmarkConfig, run_benchmark
    from usaf.eval.report import save_report

    ds_list = [d.strip() for d in config.eval_datasets.split(",") if d.strip()]
    if not ds_list:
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
            datasets=ds_list,
            max_samples=config.eval_samples,
            seq_len=config.seq_len,
        ),
        model_name=config.model_path,
    )
    results.print()
    # save_report prints the path itself.
    save_report(results, config.eval_report)


def _run_training(config, moe_cfg, model, cache, q_dict, device, scaler,
                  train_samples, eval_samples, heldout_samples,
                  _train_names, _shapes, train_layers,
                  layers, embed, rotary, norm_fn, lm_head,
                  router_params=None,
                  model_cfg=None,
                  resume_ckpt=None):
    """Run the full training loop using pre-extracted layer references."""

    N_LAYERS = moe_cfg.num_layers
    _expert_modules = _expert_module_names(moe_cfg)
    # The expert TENSORS, as names. The skip used to be "is this name under one
    # of the expert modules", which is right when the experts are a module of
    # their own and wrong when they are not: a release that inlines them into
    # block_sparse_moe puts the router in the same place, so the router was
    # skipped along with the experts, stayed on the meta device, and the backward
    # died on it. The expert tensors are named exactly; nothing else under the
    # module is one.
    _expert_tensor_names = {
        f"{moe_cfg.expert_prefix.format(i=li)}.{pn}"
        for li in moe_cfg.moe_layers
        for pn in moe_cfg.expert_param_names
    }
    DETACH_AT = min(train_layers) - 1
    EVAL_MAX = len(eval_samples) if config.eval_file else 6
    N_IMP = 1 if os.environ.get("SMOKE_N") else max(1, config.importance_samples)
    RESELECT_DROP = config.reselect_drop
    MICROBATCH = config.microbatch
    ACCUM = config.accum
    SEQ = config.seq_len
    FRAC = config.frac
    LR_PEAK = config.lr_peak
    # The router gate is not an expert weight. Its entries are ~0.006 and they
    # feed a softmax over 32 experts, so a learning rate in the same range as
    # the experts does not tune it - it multiplies it. A run at the expert LR
    # grew one router from rms 0.0057 to 0.9041, 158x, and the model then
    # produced noise while its training loss fell to 0.001. Routed garbage,
    # measured as a flat loss.
    ROUTER_LR = router_learning_rate(LR_PEAK, config.router_lr)
    WD = config.weight_decay
    STEPS = config.steps
    # The random control keeps one set for the whole run.
    RESELECT_EVERY = 0 if config.selection != "importance" else config.reselect_every
    USE_RESIDENT = config.use_resident

    from usaf.checkpoint import save_sparse_checkpoint
    from usaf.moe_loader import SparseGradStore, TopKImportanceStore
    from usaf.quantization import dequantize_4bit
    from usaf.sparse_optim import SparseAdam

    # Filled in once _prelude exists, just below.
    FROZEN_CACHE = None

    # --log-dir was accepted and ignored. Resolve it to a concrete file once,
    # here, and only open it per step so nothing is created for a run that is
    # going to be interrupted before its first step finishes.
    LOG_PATH = None
    if config.log_dir:
        os.makedirs(config.log_dir, exist_ok=True)
        _tag = config.tag or "run"
        LOG_PATH = os.path.join(config.log_dir, f"train_{_tag}.jsonl")
        print(f"  Log: {LOG_PATH}")

    # GraniteMoe scales embeddings by embedding_multiplier outside the Embedding module;
    # replaying the stack without it trains a different function.
    _mult = embedding_scale(model_cfg)
    if _mult != 1.0:
        print(f'  embedding_multiplier: {_mult} (HF aplica antes da camada 0)')
    embedded = scaled_embedding(embed, model_cfg)
    _base_embed = embed


    def _prelude(input_ids):
        hidden = embedded(input_ids)
        s_len = hidden.shape[1]
        pos_ids = torch.arange(s_len, device=device).unsqueeze(0)
        # The adapter builds the rotary (one per layer type). The mask uses the run dtype.
        _dt = hidden.dtype
        mask = torch.triu(
            torch.full((s_len, s_len), torch.finfo(_dt).min, device=device, dtype=_dt),
            diagonal=1).unsqueeze(0).unsqueeze(0)
        adapter = _DecoderAdapter(layers, rotary, model_cfg, hidden, pos_ids, mask)
        return hidden, pos_ids, adapter, mask

    # Frozen activation cache for layers 0..DETACH_AT, computed once per sample.
    # Declared here because later code reads it even with --no-frozen-cache.
    _cache_layers: list[int] = []
    # hidden@DETACH_AT of the evaluation samples, filled before the frozen
    # experts are freed: they are not part of the training cache.
    _eval_hidden: dict[int, torch.Tensor] = {}
    if config.use_frozen_cache:
        if DETACH_AT >= 0:
            from usaf.frozen_cache import build_frozen_cache

            _n = config.frozen_cache_n if config.frozen_cache_n > 0 else len(train_samples)
            _fc_train = train_samples[:_n]
            for _i, _s in enumerate(_fc_train):
                _s["_fidx"] = _i

            def _compute_hidden(s):
                _ids = torch.tensor(s["input_ids"], dtype=torch.long).unsqueeze(0).to(device)
                _h, _pos, _ad, _mask = _prelude(_ids)
                for _i in range(DETACH_AT + 1):
                    _h = _ad.call(_i, _h, _pos)
                return _h

            # Keep the frozen layers' experts dequantized while the cache is built, instead of
            # dequantizing them again for every sample.
            _cache_layers = sorted({
                int(_m.split(".")[2])
                for _m in cache._expert_to_params
                if _m.startswith("model.layers.")
            })
            _cache_layers = [i for i in _cache_layers if i <= DETACH_AT]
            if _cache_layers:
                print(f"  residentizando {len(_cache_layers)} camadas do cache ",
                      flush=True)
                cache.make_resident(_cache_layers)
                cache._prefetch_disabled = True
            _ck = os.path.join(config.checkpoint_dir or "checkpoints",
                               f"frozen_cache_d{DETACH_AT}.npy")
            FROZEN_CACHE = build_frozen_cache(
                # model.config does not survive nn.DataParallel: the wrapper is
                # a different object and forwards module calls, not attributes,
                # so a multi-GPU run died here asking the wrapper for a config.
                # The config is already in hand - _load_model read it from the
                # same place the weights came from - and it does not change
                # when the model gets wrapped.
                _fc_train, SEQ, model_cfg.hidden_size, DETACH_AT,
                cache_source_key(config.model_path, model_cfg),
                _compute_hidden, _ck,
            )
            print(f"  Frozen cache: layers 0..{DETACH_AT} for {len(_fc_train)} samples")
            # The frozen layers are no longer read by anything: the cache holds
            # their activations and free_frozen drops their 4-bit entries. Leaving
            # them resident would keep 11.7 GB of host RAM occupied for the rest
            # of the run, next to the resident set that the trainable layers
            # need, and make_resident checks the budget against what is already
            # held - so holding both is how the second one gets skipped.
            if _cache_layers:
                # Generation, the eval report and samples left out of the cache
                # all run the frozen layers again, so their experts must stay.
                _can_free = (_n >= len(train_samples)
                             and not config.generate_after
                             and not config.eval_report)
                if _can_free:
                    if config.eval_every > 0:
                        with torch.no_grad():
                            for _s in eval_samples[:EVAL_MAX]:
                                _eval_hidden[id(_s)] = _compute_hidden(_s).cpu()
                        cache.evict_all()
                    cache.free_frozen(DETACH_AT)
                # Keep the resident set: the importance pass still needs those expert weights.
                cache._prefetch_disabled = False
                print("  resident mantida ate o importance pass", flush=True)
        else:
            print("  Frozen cache skipped: no layer is frozen (train-from is 0)")

    def _hidden_at_detach(sample, adapter, hidden, pos_ids):
        """Output of the frozen layers for one sample, cached when possible."""
        if FROZEN_CACHE is not None and "_fidx" in sample:
            from usaf.frozen_cache import get_hidden
            return get_hidden(FROZEN_CACHE, sample["_fidx"], device).to(hidden.dtype)
        if id(sample) in _eval_hidden:
            return _eval_hidden[id(sample)].to(device)
        for i in range(DETACH_AT + 1):
            hidden = adapter.call(i, hidden, pos_ids)
        return hidden

    def _head_loss(hidden, labels):
        logits = scaled_logits(lm_head, model_cfg, hidden, norm_fn)
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        # ignore_index=-100 is not optional. cross_entropy only treats -100 as
        # "no target here" when told to; left at the default 0 it is used as a
        # class index, and the result is nan rather than an error. A dataset that
        # masks its prompt tokens - which is how a chat dataset is built - sends
        # every run to nan, and the finiteness guard then skips every step and
        # the run reports Complete having done nothing.
        return nn.functional.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1), ignore_index=-100)

    evals = []

    @torch.no_grad()
    def _eval_ppl(samples, max_n=EVAL_MAX):
        """Token-weighted perplexity over the first ``max_n`` held-out samples.

        The frozen layers come from the cache when it holds the sample.
        """
        if not samples:
            return None
        total_loss = 0.0
        total_tok = 0
        for s in samples[:max_n]:
            ids = torch.tensor(s["input_ids"], dtype=torch.long).unsqueeze(0).to(device)
            lbl = torch.tensor(s["labels"], dtype=torch.long).unsqueeze(0).to(device)
            h, pos, ad, mask = _prelude(ids)
            h = _hidden_at_detach(s, ad, h, pos)
            for i in range(DETACH_AT + 1, N_LAYERS):
                h = ad.call(i, h, pos)
            n_tok = int((lbl[:, 1:] != -100).sum().item())
            if n_tok:
                total_loss += _head_loss(h, lbl).item() * n_tok
                total_tok += n_tok
            cache.evict_all()
        if total_tok <= 0:
            return None
        return math.exp(total_loss / total_tok)

    def fwd_bwd_imp(sample):
        """Forward+backward used only by the importance phase.

        The expert weights are injected into the modules by forward
        pre-hooks, so the sparse-gradient hooks registered on them only
        fire if the backward pass actually walks back through the decoder
        layers. Detaching the final hidden state (h_last) severs the graph
        produced by the forward loop, so a plain loss.backward() would only
        ever reach h_last itself and the experts would receive no gradient
        at all.

        We therefore keep the per-layer inputs, and after computing the
        head loss we re-run each captured layer in reverse, threading the
        incoming gradient through it manually. This mirrors what
        fwd_bwd() below does during real training.
        """
        ids = torch.tensor([sample["input_ids"]], dtype=torch.long).to(device)
        lbl = torch.tensor([sample["labels"]], dtype=torch.long).to(device)
        hidden, pos_ids, ad, mask = _prelude(ids)
        # no_grad: the backward below is threaded layer by layer, and a graph here would
        # pin every layer's expert weights at once.
        xs_imp = []
        with torch.no_grad():
            hidden = _hidden_at_detach(sample, ad, hidden, pos_ids)
            for i in range(DETACH_AT + 1, N_LAYERS):
                xs_imp.append(hidden)
                hidden = ad.call(i, hidden, pos_ids)
        cache.evict_all()
        h_last = hidden.detach().requires_grad_(True)
        loss = _head_loss(h_last, lbl)
        loss.backward()
        g_imp = h_last.grad
        for j in range(len(xs_imp) - 1, -1, -1):
            x2 = xs_imp[j].detach().requires_grad_(True)
            out = ad.call(DETACH_AT + 1 + j, x2, pos_ids)
            out.backward(g_imp)
            g_imp = x2.grad
            cache.evict_all()
        return loss.item()

    def _do_export():
        # Also reached from the resume path, so a finished run can still be exported.
        if not config.export_path:
            return
        print(f"\nExporting merged weights to {config.export_path}...")
        # A failed export used to print a line and let the run finish, so the
        # exit code was 0 and the report said Complete. The export is the entire
        # reason for the second command in "train on one machine, export on
        # another" - a run that trains for hours and then quietly produces no
        # model is worse than one that stops, because nothing tells you to go
        # looking. config.export_path being set means the user asked for it, so a
        # failure here is fatal.
        from usaf.checkpoint import export_merged_weights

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
    if resume_ckpt is None:
        imp_store = TopKImportanceStore(_shapes, frac=FRAC)
        for mname, mod in _expert_modules_by_name(
                model, _expert_modules).items():
            mod._grad_capture = (imp_store, mname)

        print("Importance phase...")
        t0 = time.time()
        for imp_i in range(N_IMP):
            s = train_samples[imp_i % len(train_samples)]
            loss_imp = fwd_bwd_imp(s)
            print(f"  imp {imp_i+1}/{N_IMP} | loss {loss_imp:.4f} | {time.time()-t0:.0f}s")

        active_idx = imp_store.select(FRAC)
        if config.selection == "random":
            _gen = torch.Generator().manual_seed(config.seed)
            active_idx = {
                _n: torch.randperm(math.prod(_shapes[_n]),
                                   generator=_gen)[:_i.numel()]
                for _n, _i in sorted(active_idx.items())
            }
        if config.selection == "none":
            active_idx = {_n: _i[:0] for _n, _i in active_idx.items()}
        # Release the candidates now that they have been ranked. The store keeps
        # cand_mult times the budget for every expert slice of every tensor, and
        # for ZAYA that is 805M values in float32 plus the same number of int64
        # indices: 9.66 GB, held for the rest of the run by a local that nothing
        # else refers to. The first ZAYA run with a real active set was killed
        # by the OOM killer at the step-50 reselect with 20.1 GB already used and
        # this 9.66 GB sitting unused beside it.
        imp_store.zero_()
        # The frozen cache's resident set was kept alive through the importance
        # pass for the reason in the build block. Nothing reads it after this:
        # the trainable layers have their own resident set, and holding two of
        # them is what makes the second one get skipped for want of memory.
        if _cache_layers:
            cache._resident.clear()
            cache._resident_active = False
            print("  resident do cache liberada apos o importance pass", flush=True)
        # An empty selection means the expert forward was not patched: the loss would still
        # fall while no expert weight trains, so stop.
        if not active_idx:
            _n_mods = len(_expert_modules_by_name(model, _expert_modules))
            raise SystemExit(
                f"the importance pass captured nothing, so no expert weight "
                f"would be trained. {_n_mods} expert modules were found at "
                f"{sorted(_expert_modules)[:2]}, and the sparse-gradient hooks "
                f"that would have filled them run inside the replaced expert "
                f"forward - so this model's expert container is not one USAF "
                f"patches. The loss would still fall, on the non-expert "
                f"parameters alone."
            )
        ta = sum(i.numel() for i in active_idx.values())
        te = sum(math.prod(_shapes[fn]) for fn in active_idx if fn in _shapes)
        print(f"Active: {ta:,}/{te:,} ({100*ta/max(te,1):.4f}%)")

        masters = {}
        for fname, aidx in active_idx.items():
            aidx = aidx.reshape(-1).to(torch.long)
            entry = q_dict.get(fname)
            if entry is None:
                continue
            if isinstance(entry, dict):
                t = dequantize_4bit(entry["q"], entry["s"], entry["z"], entry["shape"], group_size=128)
            else:
                t = dequantize_4bit(entry[0], entry[1], entry[2], entry[3], group_size=128)
            vals = t.reshape(-1).index_select(0, aidx).float()
            del t
            p = nn.Parameter(vals, requires_grad=False)
            masters[fname] = p
            cache.overlays[fname] = (aidx, p)

        losses = []
        start_step = 1
    else:
        print(f"Resuming: restoring active_idx ({len(resume_ckpt['active_idx'])} tensors) "
              f"and masters ({len(resume_ckpt['masters'])} tensors)")
        active_idx = _apply_resume_overlays(resume_ckpt, cache)
        masters = {
            fname: cache.overlays[fname][1] for fname in resume_ckpt["masters"]
        }
        losses = list(resume_ckpt.get("losses", []))
        start_step = resume_ckpt.get("step", 0) + 1
        if start_step > STEPS:
            print(f"Checkpoint step {start_step-1} >= total steps {STEPS}, nothing to train")
            # still export: coming back to a finished run to produce the
            # merged model is the ordinary reason to resume it at all.
            _do_export()
            return losses

    sparse_store = SparseGradStore(active_idx, _shapes)
    for mname, mod in _expert_modules_by_name(
            model, _expert_modules).items():
        mod._grad_capture = (sparse_store, mname)

    if USE_RESIDENT and resume_ckpt is None:
        cache.make_resident(train_layers)
        cache.apply_resident_overlays(active_idx, masters)
        cache._prefetch_disabled = True

    # Separate optimizer for the router (gate) weights.
    # Adam on fp16 DirectML falls back to CPU and produces NaN, so we use
    # plain SGD with momentum - the same choice the root train.py makes.
    router_opt = None
    if router_params:
        router_opt = torch.optim.SGD(list(router_params.values()), lr=ROUTER_LR,
                                      momentum=0.9, weight_decay=WD)
        _rn = sum(p.numel() for p in router_params.values())
        print(f"  Router gates: {len(router_params)} params, {_rn:,} elements, "
              f"SGD+momentum lr={ROUTER_LR:g}, {LR_PEAK / ROUTER_LR:.0f}x "
              f"lower than the experts")

    if resume_ckpt is not None:
        _n_r = _restore_routers(resume_ckpt, router_params or {})
        print(f"  Router gates restored: {_n_r}")
        if router_opt is not None and resume_ckpt.get("router_optimizer"):
            router_opt.load_state_dict(resume_ckpt["router_optimizer"])
            # The saved state carries the old rate; this run's flag decides it.
            for _g in router_opt.param_groups:
                _g["lr"] = ROUTER_LR

    opt = SparseAdam(masters, active_idx=active_idx, lr=LR_PEAK, weight_decay=WD, compact_params=True)
    if resume_ckpt is not None and "optimizer" in resume_ckpt:
        opt.load_state_dict(resume_ckpt["optimizer"])
        print(f"  Optimizer state restored (step {opt._step})")
    print(f"Optimizer: {opt.optimizer_memory_mb:.1f}MB")

    def fwd_bwd(batch, zero_store=True):
        if isinstance(batch, dict):
            batch = [batch]
        if zero_store:
            sparse_store.zero_()
        ids = torch.stack([torch.tensor(s["input_ids"], dtype=torch.long) for s in batch]).to(device)
        lbl = torch.stack([torch.tensor(s["labels"], dtype=torch.long) for s in batch]).to(device)
        hidden, pos_ids, ad, mask = _prelude(ids)

        with torch.no_grad():
            _cached = FROZEN_CACHE is not None and all("_fidx" in s for s in batch)
            if _cached:
                from usaf.frozen_cache import get_hidden
                hidden = torch.cat(
                    [get_hidden(FROZEN_CACHE, s["_fidx"], device) for s in batch],
                    dim=0).to(hidden.dtype)
            else:
                for i in range(DETACH_AT + 1):
                    hidden = ad.call(i, hidden, pos_ids)
            cache.evict_all()
            xs = []
            for i in range(DETACH_AT + 1, N_LAYERS):
                xs.append(hidden)
                hidden = ad.call(i, hidden, pos_ids)
            cache.evict_all()

        h_last = hidden.detach().requires_grad_(True)
        loss = _head_loss(h_last, lbl)

        # Scale the loss before backward so fp16 gradients do not underflow to
        # zero; the step loop divides the captured grads by loss_scale*ACCUM to
        # recover the true gradient. Reading loss_scale from the enclosing
        # scope is safe: fwd_bwd is only invoked from the training loop, after
        # loss_scale has been initialised.
        (loss * loss_scale).backward()

        g = h_last.grad
        for j in range(len(xs) - 1, -1, -1):
            i = DETACH_AT + 1 + j
            x2 = xs[j].detach().requires_grad_(True)
            out = ad.call(i, x2, pos_ids)
            out.backward(g)
            g = x2.grad
            cache.evict_all()

        return loss.item()

    if resume_ckpt is None:
        losses = []
    # Carry on through the data instead of starting the same batches again.
    si = (start_step - 1) * ACCUM * MICROBATCH
    t_start = time.time()
    good_streak = 0
    loss_scale = 4096.0

    def _report_eval(at_step):
        ppl = _eval_ppl(eval_samples)
        if ppl is None:
            return
        evals.append((at_step, ppl))
        print(f"  [eval {at_step}] ppl={ppl:.4f}", flush=True)
        if LOG_PATH:
            with open(LOG_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps({"step": at_step, "eval_ppl": round(ppl, 4)}) + "\n")

    print(f"\n=== Training ({STEPS} steps) ===\n")
    def do_reselect(_step):
        """RigL: one dense importance pass, then merge top-k into the active set.

        The universal CLI kept --reselect-every, printed "RigL: every N steps"
        and wrote the number into the checkpoint, but never reselected: the
        variable was read once and used once more, to record itself. Only the
        standalone root train.py had this. A name on a flag is not behaviour.
        """
        nonlocal active_idx, masters, sparse_store
        t0 = time.time()
        print(f"  [reselect step {_step}] dense importance pass...", flush=True)

        _imp = TopKImportanceStore(_shapes, frac=FRAC)
        for _m, _mod in _expert_modules_by_name(
                model, _expert_modules).items():
            _mod._grad_capture = (_imp, _m)

        for _k in range(N_IMP):
            fwd_bwd_imp(train_samples[(si + _k) % len(train_samples)])
        # Twice the budget, best first, so there are inactive weights to grow.
        ranked = _imp.select(min(1.0, 2 * FRAC))
        _imp.zero_()
        del _imp

        _new_active = {}
        _new_masters = {}
        _kept_n = _dropped_n = _grown_n = 0

        for fname, old in active_idx.items():
            old = old.reshape(-1).to(torch.long)
            vals = masters[fname].data.float()
            entry = q_dict[fname]
            if isinstance(entry, dict):
                t = dequantize_4bit(entry["q"], entry["s"], entry["z"],
                                    entry["shape"], group_size=128)
            else:
                t = dequantize_4bit(entry[0], entry[1], entry[2], entry[3],
                                    group_size=128)
            base = t.reshape(-1)

            cand = ranked.get(fname, old[:0])
            cand = cand[~torch.isin(cand, old)]
            n = min(int(round(old.numel() * RESELECT_DROP)), cand.numel())
            # Drop the weights that moved least from the released model.
            delta = (vals - base[old].float()).abs()
            drop = torch.topk(delta, n, largest=False).indices
            keep = torch.ones(old.numel(), dtype=torch.bool)
            keep[drop] = False
            grown = cand[:n]

            _new_active[fname] = torch.cat([old[keep], grown])
            _new_masters[fname] = torch.nn.Parameter(
                torch.cat([vals[keep], base[grown].float()]),
                requires_grad=False)
            # A dropped weight goes back to its released value, so the model
            # being trained stays identical to what the checkpoint holds.
            if USE_RESIDENT and n:
                cache.apply_resident_overlays(
                    {fname: old[drop]},
                    {fname: torch.nn.Parameter(base[old[drop]].float(),
                                               requires_grad=False)})
            _kept_n += int(keep.sum())
            _dropped_n += n
            _grown_n += n
            del t, base

        active_idx = _new_active
        masters = _new_masters
        sparse_store = SparseGradStore(active_idx, _shapes)
        for _m, _mod in _expert_modules_by_name(
                model, _expert_modules).items():
            _mod._grad_capture = (sparse_store, _m)

        cache.overlays.clear()
        for fname, aidx in active_idx.items():
            cache.overlays[fname] = (
                aidx.reshape(-1).to(torch.long), masters[fname])
        if USE_RESIDENT:
            cache.apply_resident_overlays(active_idx, masters)
        # Carry the Adam moments across the reselection. Building a fresh
        # SparseAdam here threw m and v away every reselect_every steps
        # and rewound the step counter, and the checkpoint then recorded
        # that rewound number: resuming a run that had reselected came
        # back saying step 1 when the run was at step 3. reselect() maps
        # each surviving element back to its old moment and leaves newly
        # activated ones clean.
        _lr_keep = opt.lr
        opt.reselect(masters, active_idx)
        opt.lr = _lr_keep
        _ta = sum(i.numel() for i in active_idx.values())
        _te = sum(math.prod(_shapes[fn]) for fn in active_idx if fn in _shapes)
        print(f"  [reselect] kept={_kept_n:,} dropped={_dropped_n:,} "
              f"grown={_grown_n:,} active={_ta:,} "
              f"({100*_ta/max(_te,1):.4f}%) in {time.time()-t0:.0f}s",
              flush=True)
    # The starting point every later number is compared with.
    if config.eval_every > 0 and eval_samples and resume_ckpt is None:
        _report_eval(0)

    for step in range(start_step, STEPS + 1):
        t_step = time.time()

        if step <= max(1, int(STEPS * 0.05)):
            lr = LR_PEAK * step / max(1, int(STEPS * 0.05))
        else:
            progress = (step - max(1, int(STEPS * 0.05))) / max(1, STEPS - max(1, int(STEPS * 0.05)))
            lr = LR_PEAK * 0.1 + LR_PEAK * 0.9 * 0.5 * (1 + math.cos(math.pi * progress))
        opt.lr = lr
        if router_opt is not None:
            # The router follows the same warmup and decay as the experts.
            for _g in router_opt.param_groups:
                _g["lr"] = ROUTER_LR * lr / LR_PEAK

        if RESELECT_EVERY > 0 and step > 1 and step % RESELECT_EVERY == 0:
            do_reselect(step)
            opt.lr = lr

        sparse_store.zero_()
        if router_params:
            for p in router_params.values():
                p.grad = None
        step_loss = 0.0

        for a in range(ACCUM):
            mb = []
            for _ in range(MICROBATCH):
                mb.append(train_samples[si % len(train_samples)])
                si += 1
                if si % len(train_samples) == 0:
                    random.Random(config.seed).shuffle(train_samples)
            lv = fwd_bwd(mb, zero_store=False)
            step_loss += lv

        step_loss /= ACCUM

        denom = loss_scale * ACCUM
        cg = {n: v / denom for n, v in sparse_store.compact.items()}
        # Router grads come from the same scaled backward as the experts.
        for p in router_params.values() if router_params else ():
            if p.grad is not None:
                p.grad.data.div_(denom)
        finite = all(torch.isfinite(v).all().item() for v in cg.values())
        if router_params:
            finite = finite and all(
                torch.isfinite(p.grad).all().item()
                for p in router_params.values() if p.grad is not None
            )

        if finite:
            opt.step(compact_grads=cg)
            if router_opt is not None:
                router_opt.step()
            if USE_RESIDENT:
                cache.sync_resident(active_idx, masters)
            good_streak += 1
            if good_streak % 200 == 0:
                loss_scale = min(loss_scale * 2, 65536.0)
        else:
            loss_scale = max(loss_scale / 2, 64.0)

        cache.evict_all()
        losses.append(step_loss)

        dt = time.time() - t_step
        eta_h = (STEPS - step) * dt / 3600
        tok_s = ACCUM * MICROBATCH * SEQ / dt

        log_msg = f"  {step:3d}/{STEPS} | loss {step_loss:.4f} | {tok_s:.0f} tok/s | LR {lr:.1e} | RAM {ram():.1f}G | ETA {eta_h:.1f}h"
        if resume_ckpt is not None:
            log_msg += " | resumed"
        print(log_msg, flush=True)

        # --eval-every was accepted and then ignored, so a run reported nothing
        # about its own progress until the very end. On a long job that is the
        # difference between seeing the loss go sideways at step 40 and finding
        # out at step 400. The evaluation runs after the step has been applied,
        # so it reflects the current weights.
        if config.eval_every > 0 and step % config.eval_every == 0 and eval_samples:
            _report_eval(step)

        # --log-dir used to be accepted and then ignored, so a run left no
        # machine-readable trace of what it did. One JSON object per step,
        # appended as the run goes, so a long job can be inspected while it is
        # still going instead of only from the final summary.
        if LOG_PATH:
            with open(LOG_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "step": step, "loss": step_loss, "lr": lr,
                    "scale": loss_scale, "finite": finite,
                    "sec": round(dt, 2), "ram": round(ram(), 2),
                    "tok_s": round(tok_s, 1),
                }) + "\n")

        if config.save_every > 0 and step % config.save_every == 0:
            ckpt_path = os.path.join(config.checkpoint_dir, f"sparse_step-{step}.pt")
            save_sparse_checkpoint(
                ckpt_path, masters, active_idx, opt.state_dict(),
                {"model": config.model_path, "steps": STEPS, "frac": FRAC,
                 "lr": LR_PEAK, "seq_len": SEQ, "microbatch": MICROBATCH, "accum": ACCUM,
                 "train_from": config.train_from, "reselect_every": RESELECT_EVERY,
                 "save_every": config.save_every, "tag": config.tag},
                step, losses, list(train_layers), metric=step_loss,
                routers=router_params,
                router_optimizer=router_opt.state_dict() if router_opt else None,
            )
            print(f"  >>> checkpoint saved: {ckpt_path}", flush=True)

    # Always leave a checkpoint when an export was asked for, even with --save-every 0.
    if (config.export_path or config.export_hf_path
            or config.save_every == 0):
        final = os.path.join(config.checkpoint_dir, "sparse_final.pt")
        save_sparse_checkpoint(
            final, masters, active_idx, opt.state_dict(),
            {"model": config.model_path, "steps": STEPS, "frac": FRAC,
             "lr": LR_PEAK, "seq_len": SEQ, "microbatch": MICROBATCH,
             "accum": ACCUM, "train_from": config.train_from,
             "reselect_every": RESELECT_EVERY, "save_every": config.save_every,
             "tag": config.tag},
            step, losses, list(train_layers), metric=step_loss,
            routers=router_params,
            router_optimizer=router_opt.state_dict() if router_opt else None,
        )
        print(f"  >>> final checkpoint saved: {final}", flush=True)

        if config.export_hf_path:
            # A plain model directory, for anyone who wants to run the result
            # somewhere that is not this project. The 4-bit export above is for
            # resuming and for a 4-bit runtime; it is not a model, and handing it
            # to something that expects weights gets a file that describes
            # numbers rather than a model that answers.
            from usaf.export_hf import export_hf_model

            try:
                export_hf_model(
                    config.model_path, config.quant_path, final,
                    config.export_hf_path,
                )
                print(f"  >>> HF model written: {config.export_hf_path}",
                      flush=True)
            except Exception as e:
                raise SystemExit(
                    f"--export-hf was requested but the export failed: "
                    f"{type(e).__name__}: {e}"
                ) from e

    # Sample generation. The expert hooks and overlays are already in place, so a plain
    # forward through the model uses the trained values.
    if config.generate_after:
        try:
            tokenizer = _get_tokenizer(config.model_path)
            if tokenizer is None:
                print("\n[generate] no tokenizer for this model, skipping",
                      flush=True)
            else:
                # DataParallel wraps the module but does not forward generate, so the unwrapped model is what samples.
                _gen_model = model.module if hasattr(model, "module") else model
                _gen_model.eval()
                for _prompt in config.generate_after.split("||"):
                    _prompt = _prompt.strip()
                    if not _prompt:
                        continue
                    # A prompt whose shape is never seen in training gets a
                    # different distribution whatever the weights say, and the
                    # difference reads as "it did not learn the habit". Wrapping
                    # the prompt the way the dataset wraps it removes that as a
                    # reason, and the model is judged on whether it produces the
                    # habit rather than on whether it can guess a template.
                    _text = (
                        config.prompt_prefix + _prompt + config.prompt_suffix
                        if config.prompt_prefix is not None
                        else _prompt
                    )
                    _inputs = tokenizer(_text, return_tensors="pt").to(device)
                    with torch.no_grad():
                        _out = _gen_model.generate(
                            **_inputs,
                            max_new_tokens=config.generate_tokens,
                            do_sample=False,
                            temperature=None,
                            top_p=None,
                            # pad_token_id 0 is a real id, not a missing one.
                            # `or` treated it as absent and filled with eos
                            # instead, which for a tokenizer that uses 0 is
                            # the one value the model has certainly seen.
                            pad_token_id=(
                                tokenizer.pad_token_id
                                if tokenizer.pad_token_id is not None
                                else tokenizer.eos_token_id
                            ),
                        )
                    _new = _out[0][_inputs["input_ids"].shape[1]:]
                    print()
                    print("=" * 66)
                    print(f"PROMPT: {_prompt}")
                    print("-" * 66)
                    print(tokenizer.decode(_new, skip_special_tokens=True))
                    print("=" * 66, flush=True)
                _gen_model.train()
        except Exception as _gen_err:  # noqa: BLE001
            # Generation is a demonstration, not the point of the run. Losing it
            # must not turn a finished training run into a failed one, but it
            # must not be silent either: the reason goes to stdout.
            print(f"\n[generate] failed: {type(_gen_err).__name__}: {_gen_err}",
                  flush=True)
    t_total = time.time() - t_start
    skipped = sum(1 for l in losses if not math.isfinite(l))

    print("\n=== Complete ===")
    print(f"Time: {t_total/3600:.1f}h")
    print(f"Loss: {losses[0]:.4f} -> {losses[-1]:.4f}")
    print(f"Skipped: {skipped}/{STEPS} steps")
    print(f"Peak RAM: {ram():.1f}GB")

    _do_export()

    return losses


if __name__ == "__main__":
    main()
