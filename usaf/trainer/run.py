"""Load the model for a given set of trainable layers, then train or evaluate it."""
import torch.nn as nn

from usaf.expert_loading import _load_model
from usaf.model_factory import get_param_patterns
from usaf.train_data import _check_resume_path
from usaf.trainer.evaluation import run_eval_only
from usaf.trainer.loop import run_training


def load_and_run(config, moe_cfg, device, n_gpus, layers,
                 train_samples, eval_samples):
    """One attempt at a run with ``layers`` trainable. Returns the model.

    Everything allocated here is local, so after an out-of-memory error
    ``gc.collect()`` is enough to release it before the next attempt.
    """
    print(f"\nLoading model... (trainable: {len(layers)} layers)")
    model, cache, q_dict, _, _, router_params, model_cfg = _load_model(
        config, moe_cfg, device, layers)

    if config.use_multi_gpu and n_gpus > 1 and config.use_cuda:
        model = nn.DataParallel(model)

    patterns = get_param_patterns(moe_cfg)
    train_names = []
    for li in sorted(layers):
        train_names.extend(patterns.get(li, []))  # dense layers have none

    def q_shape(name):
        entry = q_dict[name]
        if isinstance(entry, dict):
            return tuple(entry["shape"])
        return tuple(entry[3])

    shapes = {name: q_shape(name) for name in train_names}

    base = model.module if hasattr(model, 'module') else model
    if hasattr(base, 'model') and hasattr(base.model, 'layers'):
        transformer = base.model
    elif hasattr(base, 'transformer') and hasattr(base.transformer, 'layers'):
        transformer = base.transformer
    else:
        raise RuntimeError(
            "Cannot find transformer layers in model. Expected .model.layers"
            " or .transformer.layers")

    resume = None
    resume_path = _check_resume_path(config.resume_path)
    if resume_path:
        print(f"Resuming from checkpoint: {resume_path}")
        from usaf.checkpoint import load_sparse_checkpoint
        resume = load_sparse_checkpoint(resume_path)
        print(f"  Resumed at step {resume.get('step', 0)}, "
              f"{len(resume.get('losses', []))} logged losses")

    print("\nStarting training...")
    print(f"  Sparsity: {config.frac*100:.1f}%")
    print(f"  RigL: every {config.reselect_every} steps")
    if config.eval_only:
        run_eval_only(config, model, cache, device, resume)
        return model

    run_training(config, moe_cfg, model, cache, q_dict, device,
                 train_samples, eval_samples,
                 train_names, shapes, layers,
                 transformer.layers, transformer.embed_tokens, transformer.rotary_emb,
                 transformer.norm, base.lm_head,
                 router_params=router_params,
                 model_cfg=model_cfg,
                 resume_ckpt=resume)
    return model
