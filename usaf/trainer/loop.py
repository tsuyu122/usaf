"""The sparse training loop."""
import json
import math
import os
import random
import time

import psutil
import torch

from usaf.expert_loading import _expert_module_names
from usaf.train_data import _apply_resume_overlays, _restore_routers
from usaf.trainer.evaluation import eval_perplexity
from usaf.trainer.export import export_hf, export_merged, generate_samples, save_checkpoint
from usaf.trainer.frozen import build_activation_cache
from usaf.trainer.replay import Replay
from usaf.trainer.reselect import reselect
from usaf.trainer.selection import attach_grad_capture, initial_selection


def router_learning_rate(lr_peak: float, router_lr: float) -> float:
    """The rate the router gates move at, given the rate the experts move at.

    ``0`` means a hundredth of the expert rate. The gate weights are about 0.006
    and feed a softmax over the experts, so the expert rate replaces the gate
    instead of tuning it: a measured run at that rate grew a router from rms
    0.0057 to 0.9041 and answered in noise while its training loss fell to 0.001.
    """
    return router_lr if router_lr > 0 else lr_peak * 0.01


def ram() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / 1024**3


def lr_at(step: int, steps: int, lr_peak: float) -> float:
    """Linear warmup over 5% of the steps, then cosine decay to a tenth of the peak."""
    warmup = max(1, int(steps * 0.05))
    if step <= warmup:
        return lr_peak * step / warmup
    progress = (step - warmup) / max(1, steps - warmup)
    return lr_peak * 0.1 + lr_peak * 0.9 * 0.5 * (1 + math.cos(math.pi * progress))


def run_training(config, moe_cfg, model, cache, q_dict, device,
                 train_samples, eval_samples,
                 train_names, shapes, train_layers,
                 layers, embed, rotary, norm_fn, lm_head,
                 router_params=None,
                 model_cfg=None,
                 resume_ckpt=None):
    """Run the full training loop using pre-extracted layer references."""

    expert_modules = _expert_module_names(moe_cfg)
    detach_at = min(train_layers) - 1
    eval_max = len(eval_samples) if config.eval_file else 6
    n_imp = 1 if os.environ.get("SMOKE_N") else max(1, config.importance_samples)
    router_lr = router_learning_rate(config.lr_peak, config.router_lr)
    steps = config.steps
    # The random control keeps one set for the whole run.
    reselect_every = 0 if config.selection != "importance" else config.reselect_every

    from usaf.moe_loader import SparseGradStore
    from usaf.sparse_optim import SparseAdam

    log_path = None
    if config.log_dir:
        os.makedirs(config.log_dir, exist_ok=True)
        log_path = os.path.join(config.log_dir, f"train_{config.tag or 'run'}.jsonl")
        print(f"  Log: {log_path}")

    def log(record):
        if log_path:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")

    replay = Replay(cache, device, layers, embed, rotary, norm_fn, lm_head,
                    model_cfg, moe_cfg.num_layers, detach_at)
    cache_layers = []
    if config.use_frozen_cache:
        cache_layers = build_activation_cache(
            config, replay, train_samples, eval_samples, eval_max)

    if resume_ckpt is None:
        active_idx, masters = initial_selection(
            config, replay, model, expert_modules, q_dict, shapes,
            train_samples, n_imp, cache_layers)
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
        if start_step > steps:
            print(f"Checkpoint step {start_step-1} >= total steps {steps}, nothing to train")
            # Coming back to a finished run to export it is the ordinary reason to resume it.
            export_merged(config, masters, active_idx)
            return losses

    sparse_store = SparseGradStore(active_idx, shapes)
    attach_grad_capture(model, expert_modules, sparse_store)

    if config.use_resident and resume_ckpt is None:
        cache.make_resident(train_layers)
        cache.apply_resident_overlays(active_idx, masters)
        cache._prefetch_disabled = True

    # The router gates have their own optimizer: plain SGD with momentum, because
    # Adam on fp16 DirectML falls back to the CPU and produces NaN.
    router_opt = None
    if router_params:
        router_opt = torch.optim.SGD(list(router_params.values()), lr=router_lr,
                                     momentum=0.9, weight_decay=config.weight_decay)
        n_router = sum(p.numel() for p in router_params.values())
        print(f"  Router gates: {len(router_params)} params, {n_router:,} elements, "
              f"SGD+momentum lr={router_lr:g}, {config.lr_peak / router_lr:.0f}x "
              f"lower than the experts")

    if resume_ckpt is not None:
        n_restored = _restore_routers(resume_ckpt, router_params or {})
        print(f"  Router gates restored: {n_restored}")
        if router_opt is not None and resume_ckpt.get("router_optimizer"):
            router_opt.load_state_dict(resume_ckpt["router_optimizer"])
            # The saved state carries the old rate; this run's flag decides it.
            for group in router_opt.param_groups:
                group["lr"] = router_lr

    opt = SparseAdam(masters, active_idx=active_idx, lr=config.lr_peak,
                     weight_decay=config.weight_decay, compact_params=True)
    if resume_ckpt is not None and "optimizer" in resume_ckpt:
        opt.load_state_dict(resume_ckpt["optimizer"])
        print(f"  Optimizer state restored (step {opt._step})")
    print(f"Optimizer: {opt.optimizer_memory_mb:.1f}MB")

    # Carry on through the data instead of starting the same batches again.
    si = (start_step - 1) * config.accum * config.microbatch
    t_start = time.time()
    good_streak = 0
    loss_scale = 4096.0

    def report_eval(at_step):
        ppl = eval_perplexity(replay, eval_samples, eval_max)
        if ppl is None:
            return
        print(f"  [eval {at_step}] ppl={ppl:.4f}", flush=True)
        log({"step": at_step, "eval_ppl": round(ppl, 4)})

    print(f"\n=== Training ({steps} steps) ===\n")
    # The starting point every later number is compared with.
    if config.eval_every > 0 and eval_samples and resume_ckpt is None:
        report_eval(0)

    for step in range(start_step, steps + 1):
        t_step = time.time()

        lr = lr_at(step, steps, config.lr_peak)
        opt.lr = lr
        if router_opt is not None:
            # The router follows the same warmup and decay as the experts.
            for group in router_opt.param_groups:
                group["lr"] = router_lr * lr / config.lr_peak

        if reselect_every > 0 and step > 1 and step % reselect_every == 0:
            active_idx, masters, sparse_store = reselect(
                config, step, replay, model, expert_modules, q_dict, shapes,
                [train_samples[(si + k) % len(train_samples)] for k in range(n_imp)],
                n_imp, active_idx, masters, opt)
            opt.lr = lr

        sparse_store.zero_()
        if router_params:
            for p in router_params.values():
                p.grad = None
        step_loss = 0.0

        for _ in range(config.accum):
            batch = []
            for _ in range(config.microbatch):
                batch.append(train_samples[si % len(train_samples)])
                si += 1
                if si % len(train_samples) == 0:
                    random.Random(config.seed).shuffle(train_samples)
            step_loss += replay.fwd_bwd(batch, loss_scale)

        step_loss /= config.accum

        denom = loss_scale * config.accum
        grads = {n: v / denom for n, v in sparse_store.compact.items()}
        # Router grads come from the same scaled backward as the experts.
        for p in router_params.values() if router_params else ():
            if p.grad is not None:
                p.grad.data.div_(denom)
        finite = all(torch.isfinite(v).all().item() for v in grads.values())
        if router_params:
            finite = finite and all(
                torch.isfinite(p.grad).all().item()
                for p in router_params.values() if p.grad is not None
            )

        if finite:
            opt.step(compact_grads=grads)
            if router_opt is not None:
                router_opt.step()
            if config.use_resident:
                cache.sync_resident(active_idx, masters)
            good_streak += 1
            if good_streak % 200 == 0:
                loss_scale = min(loss_scale * 2, 65536.0)
        else:
            loss_scale = max(loss_scale / 2, 64.0)

        cache.evict_all()
        losses.append(step_loss)

        dt = time.time() - t_step
        eta_h = (steps - step) * dt / 3600
        tok_s = config.accum * config.microbatch * config.seq_len / dt

        log_msg = (f"  {step:3d}/{steps} | loss {step_loss:.4f} | {tok_s:.0f} tok/s | LR {lr:.1e} "
                   f"| RAM {ram():.1f}G | ETA {eta_h:.1f}h")
        if resume_ckpt is not None:
            log_msg += " | resumed"
        print(log_msg, flush=True)

        # After the step has been applied, so it reflects the current weights.
        if config.eval_every > 0 and step % config.eval_every == 0 and eval_samples:
            report_eval(step)

        if log_path:
            log({
                "step": step, "loss": step_loss, "lr": lr,
                "scale": loss_scale, "finite": finite,
                "sec": round(dt, 2), "ram": round(ram(), 2),
                "tok_s": round(tok_s, 1),
            })

        if config.save_every > 0 and step % config.save_every == 0:
            ckpt_path = os.path.join(config.checkpoint_dir, f"sparse_step-{step}.pt")
            save_checkpoint(ckpt_path, config, masters, active_idx, opt, step, losses,
                            train_layers, step_loss, router_params, router_opt, reselect_every)
            print(f"  >>> checkpoint saved: {ckpt_path}", flush=True)

    # Always leave a checkpoint when an export was asked for, even with --save-every 0.
    if config.export_path or config.export_hf_path or config.save_every == 0:
        final = os.path.join(config.checkpoint_dir, "sparse_final.pt")
        save_checkpoint(final, config, masters, active_idx, opt, step, losses,
                        train_layers, step_loss, router_params, router_opt, reselect_every)
        print(f"  >>> final checkpoint saved: {final}", flush=True)
        export_hf(config, final)

    generate_samples(config, model, device)
    t_total = time.time() - t_start
    skipped = sum(1 for x in losses if not math.isfinite(x))

    print("\n=== Complete ===")
    print(f"Time: {t_total/3600:.1f}h")
    print(f"Loss: {losses[0]:.4f} -> {losses[-1]:.4f}")
    print(f"Skipped: {skipped}/{steps} steps")
    print(f"Peak RAM: {ram():.1f}GB")

    export_merged(config, masters, active_idx)

    return losses
