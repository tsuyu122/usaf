"""Precompute the frozen layers once per sample."""
import os

import torch

from usaf.layer_replay import cache_source_key


def build_activation_cache(config, replay, train_samples, eval_samples, eval_max) -> list[int]:
    """Fill ``replay.frozen_cache`` with the activations of layers ``0..detach_at``.

    Training samples that are cached get a ``_fidx``. Returns the layers whose
    experts were made resident for the build: they stay resident until the
    importance pass has run.
    """
    cache = replay.cache
    detach_at = replay.detach_at
    if detach_at < 0:
        print("  Frozen cache skipped: no layer is frozen (train-from is 0)")
        return []

    from usaf.frozen_cache import build_frozen_cache

    n = config.frozen_cache_n if config.frozen_cache_n > 0 else len(train_samples)
    cached_samples = train_samples[:n]
    for i, s in enumerate(cached_samples):
        s["_fidx"] = i

    def compute_hidden(s):
        ids = torch.tensor(s["input_ids"], dtype=torch.long).unsqueeze(0).to(replay.device)
        h, pos, adapter, _ = replay.prelude(ids)
        for i in range(detach_at + 1):
            h = adapter.call(i, h, pos)
        return h

    # Keep the frozen layers' experts dequantized while the cache is built, instead of
    # dequantizing them again for every sample.
    _cache_layers = sorted({
        int(m.split(".")[2])
        for m in cache._expert_to_params
        if m.startswith("model.layers.")
    })
    _cache_layers = [i for i in _cache_layers if i <= detach_at]
    if _cache_layers:
        print(f"  Making {len(_cache_layers)} frozen layers resident for the cache build",
              flush=True)
        cache.make_resident(_cache_layers)
        cache._prefetch_disabled = True
    path = os.path.join(config.checkpoint_dir or "checkpoints",
                        f"frozen_cache_d{detach_at}.npy")
    replay.frozen_cache = build_frozen_cache(
        # The config is passed in: model.config does not survive nn.DataParallel.
        cached_samples, config.seq_len, replay.model_cfg.hidden_size, detach_at,
        cache_source_key(config.model_path, replay.model_cfg),
        compute_hidden, path,
    )
    print(f"  Frozen cache: layers 0..{detach_at} for {len(cached_samples)} samples")

    if _cache_layers:
        # Generation, the eval report and samples left out of the cache run the
        # frozen layers again, so their experts must stay. Otherwise drop their
        # 4-bit entries: the trainable layers need the host RAM.
        can_free = (n >= len(train_samples)
                    and not config.generate_after
                    and not config.eval_report)
        if can_free:
            if config.eval_every > 0:
                with torch.no_grad():
                    for s in eval_samples[:eval_max]:
                        replay.eval_hidden[id(s)] = compute_hidden(s).cpu()
                cache.evict_all()
            cache.free_frozen(detach_at)
        cache._prefetch_disabled = False
        print("  Resident set kept until the importance pass", flush=True)
    return _cache_layers
