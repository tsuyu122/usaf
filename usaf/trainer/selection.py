"""Choose the active weights of a new run."""
import math
import time

import torch
import torch.nn as nn

from usaf.expert_loading import _expert_modules_by_name


def attach_grad_capture(model, expert_modules, store):
    """Point every expert module's sparse-gradient hook at ``store``."""
    for name, mod in _expert_modules_by_name(model, expert_modules).items():
        mod._grad_capture = (store, name)


def dequantize_entry(entry):
    """Dense tensor of one quantized-file entry, in either of its two layouts."""
    from usaf.quantization import dequantize_4bit

    if isinstance(entry, dict):
        return dequantize_4bit(entry["q"], entry["s"], entry["z"], entry["shape"], group_size=128)
    return dequantize_4bit(entry[0], entry[1], entry[2], entry[3], group_size=128)


def initial_selection(config, replay, model, expert_modules, q_dict, shapes,
                      train_samples, n_imp, cache_layers):
    """Run the importance pass and return ``(active_idx, masters)``.

    The masters are the trainable values of the active positions; they are
    registered as overlays in the expert cache.
    """
    from usaf.moe_loader import TopKImportanceStore

    cache = replay.cache
    imp_store = TopKImportanceStore(shapes, frac=config.frac)
    attach_grad_capture(model, expert_modules, imp_store)

    print("Importance phase...")
    t0 = time.time()
    for imp_i in range(n_imp):
        s = train_samples[imp_i % len(train_samples)]
        loss_imp = replay.fwd_bwd_imp(s)
        print(f"  imp {imp_i+1}/{n_imp} | loss {loss_imp:.4f} | {time.time()-t0:.0f}s")

    active_idx = imp_store.select(config.frac)
    if config.selection == "random":
        gen = torch.Generator().manual_seed(config.seed)
        active_idx = {
            name: torch.randperm(math.prod(shapes[name]), generator=gen)[:idx.numel()]
            for name, idx in sorted(active_idx.items())
        }
    if config.selection == "none":
        active_idx = {name: idx[:0] for name, idx in active_idx.items()}
    # Release the candidates: the store holds several times the budget, which on a
    # large model is gigabytes.
    imp_store.zero_()
    # The frozen cache's resident set was kept for the importance pass. The trainable
    # layers get their own; holding both makes the second one be skipped for memory.
    if cache_layers:
        cache._resident.clear()
        cache._resident_active = False
        print("  Cache resident set released after the importance pass", flush=True)
    # An empty selection means the expert forward was not patched: the loss would still
    # fall while no expert weight trains, so stop.
    if not active_idx:
        n_mods = len(_expert_modules_by_name(model, expert_modules))
        raise SystemExit(
            f"the importance pass captured nothing, so no expert weight "
            f"would be trained. {n_mods} expert modules were found at "
            f"{sorted(expert_modules)[:2]}, and the sparse-gradient hooks "
            f"that would have filled them run inside the replaced expert "
            f"forward - so this model's expert container is not one USAF "
            f"patches. The loss would still fall, on the non-expert "
            f"parameters alone."
        )
    ta = sum(i.numel() for i in active_idx.values())
    te = sum(math.prod(shapes[fn]) for fn in active_idx if fn in shapes)
    print(f"Active: {ta:,}/{te:,} ({100*ta/max(te,1):.4f}%)")

    masters = {}
    for fname, aidx in active_idx.items():
        aidx = aidx.reshape(-1).to(torch.long)
        entry = q_dict.get(fname)
        if entry is None:
            continue
        t = dequantize_entry(entry)
        vals = t.reshape(-1).index_select(0, aidx).float()
        del t
        p = nn.Parameter(vals, requires_grad=False)
        masters[fname] = p
        cache.overlays[fname] = (aidx, p)
    return active_idx, masters
