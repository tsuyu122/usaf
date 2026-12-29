"""RigL reselection: swap the least-moved active weights for better-ranked ones."""
import math
import time

import torch

from usaf.trainer.selection import attach_grad_capture, dequantize_entry


def reselect(config, step, replay, model, expert_modules, q_dict, shapes,
             samples, n_imp, active_idx, masters, opt):
    """Do one reselection and return ``(active_idx, masters, sparse_store)``.

    ``samples`` are the ones the dense importance pass runs on. ``opt`` is
    updated in place; the expert cache ends up with the new overlays.
    """
    from usaf.moe_loader import SparseGradStore, TopKImportanceStore

    cache = replay.cache
    frac = config.frac
    t0 = time.time()
    print(f"  [reselect step {step}] dense importance pass...", flush=True)

    imp = TopKImportanceStore(shapes, frac=frac)
    attach_grad_capture(model, expert_modules, imp)
    for k in range(n_imp):
        replay.fwd_bwd_imp(samples[k % len(samples)])
    # Twice the budget, best first, so there are inactive weights to grow.
    ranked = imp.select(min(1.0, 2 * frac))
    imp.zero_()
    del imp

    new_active = {}
    new_masters = {}
    kept_n = dropped_n = grown_n = 0

    for fname, old in active_idx.items():
        old = old.reshape(-1).to(torch.long)
        vals = masters[fname].data.float()
        t = dequantize_entry(q_dict[fname])
        base = t.reshape(-1)

        cand = ranked.get(fname, old[:0])
        cand = cand[~torch.isin(cand, old)]
        n = min(int(round(old.numel() * config.reselect_drop)), cand.numel())
        # Drop the weights that moved least from the released model.
        delta = (vals - base[old].float()).abs()
        drop = torch.topk(delta, n, largest=False).indices
        keep = torch.ones(old.numel(), dtype=torch.bool)
        keep[drop] = False
        grown = cand[:n]

        new_active[fname] = torch.cat([old[keep], grown])
        new_masters[fname] = torch.nn.Parameter(
            torch.cat([vals[keep], base[grown].float()]),
            requires_grad=False)
        # A dropped weight goes back to its released value, so the model being
        # trained stays identical to what the checkpoint holds.
        if config.use_resident and n:
            cache.apply_resident_overlays(
                {fname: old[drop]},
                {fname: torch.nn.Parameter(base[old[drop]].float(),
                                           requires_grad=False)})
        kept_n += int(keep.sum())
        dropped_n += n
        grown_n += n
        del t, base

    active_idx, masters = new_active, new_masters
    sparse_store = SparseGradStore(active_idx, shapes)
    attach_grad_capture(model, expert_modules, sparse_store)

    cache.overlays.clear()
    for fname, aidx in active_idx.items():
        cache.overlays[fname] = (aidx.reshape(-1).to(torch.long), masters[fname])
    if config.use_resident:
        cache.apply_resident_overlays(active_idx, masters)
    # opt.reselect carries the Adam moments of the surviving elements and the step
    # count across; a new optimizer would lose both.
    lr_keep = opt.lr
    opt.reselect(masters, active_idx)
    opt.lr = lr_keep
    ta = sum(i.numel() for i in active_idx.values())
    te = sum(math.prod(shapes[fn]) for fn in active_idx if fn in shapes)
    print(f"  [reselect] kept={kept_n:,} dropped={dropped_n:,} "
          f"grown={grown_n:,} active={ta:,} "
          f"({100*ta/max(te,1):.4f}%) in {time.time()-t0:.0f}s",
          flush=True)
    return active_idx, masters, sparse_store
