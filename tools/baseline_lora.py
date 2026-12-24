"""LoRA baseline for the USAF comparison: same data, layers, schedule and metric.

LoRA goes on the expert weights of the layers USAF trains, with the rank chosen
to match its budget (``--frac`` of those weights, at least rank 1). The router of
those layers trains as it does under USAF.

    python tools/baseline_lora.py --model M --dataset train.jsonl --eval-file eval.jsonl
"""
import argparse
import json
import math
import os
import random

import torch
from torch import nn
from torch.nn.utils import parametrize
from transformers import AutoModelForCausalLM

from usaf.model_factory import detect_model, get_trainable_layers
from usaf.train import _load_dataset, _load_eval_file, router_learning_rate


class LoRA(nn.Module):
    """W + B @ A, one pair per expert when the weight is (experts, out, in)."""

    def __init__(self, weight, frac):
        super().__init__()
        *lead, out, inp = weight.shape
        rank = max(1, round(frac * out * inp / (out + inp)))
        self.a = nn.Parameter(torch.randn(*lead, rank, inp, device=weight.device) / rank)
        self.b = nn.Parameter(torch.zeros(*lead, out, rank, device=weight.device))

    def forward(self, weight):
        return weight + (self.b @ self.a).to(weight.dtype)


def is_router(name):
    return name.endswith(("router.weight", "router.layer.weight", "mlp.gate.weight"))


def is_expert(name, module):
    return ".experts" in name and getattr(module, "ndim", 0) >= 2


def add_lora(model, layers, frac):
    """Freeze the model, then return (lora parameters, router parameters, share)."""
    model.requires_grad_(False)
    experts, routers = [], []
    for name, p in list(model.named_parameters()):
        if not any(f".layers.{i}." in name for i in layers):
            continue
        if is_router(name):
            routers.append((name, p))
        elif is_expert(name, p):
            experts.append(name)
    if not experts:
        raise SystemExit("no expert weight found: this model's naming is not covered")
    lora, total = [], 0
    for name in experts:
        path, _, leaf = name.rpartition(".")
        module = model.get_submodule(path)
        total += getattr(module, leaf).numel()
        wrapper = LoRA(getattr(module, leaf), frac)
        parametrize.register_parametrization(module, leaf, wrapper)
        lora += [wrapper.a, wrapper.b]
    for _, p in routers:
        p.data = p.data.float()
        p.requires_grad_(True)
    return lora, [p for _, p in routers], sum(p.numel() for p in lora) / total


def batch(samples, device):
    return {k: torch.tensor([s[k] for s in samples], device=device)
            for k in ("input_ids", "labels")}


@torch.no_grad()
def perplexity(model, samples, device, amp):
    total, tokens = 0.0, 0
    for s in samples:
        b = batch([s], device)
        n = int((b["labels"][:, 1:] != -100).sum())
        if not n:
            continue
        with torch.autocast(device.type, enabled=amp):
            total += model(**b, use_cache=False).loss.item() * n
        tokens += n
    return math.exp(total / tokens)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--eval-file", required=True)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--microbatch", type=int, default=2)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--wd", type=float, default=0.005)
    p.add_argument("--frac", type=float, default=0.005)
    p.add_argument("--train-from", type=int, default=0)
    p.add_argument("--log-dir", default="logs")
    p.add_argument("--tag", default="lora")
    p.add_argument("--seed", type=int, default=0, help="seed of the data order and of the adapters")
    p.add_argument("--cuda", action="store_true")
    args = p.parse_args(argv)

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if args.cuda else "cpu")
    train = _load_dataset(args.dataset, args.seq_len)[0]
    if args.seed:  # the same order usaf.train uses for this seed
        random.Random(args.seed).shuffle(train)
    evaluation = _load_eval_file(args.eval_file, args.seq_len)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16 if args.cuda else torch.float32).to(device)
    model.eval()
    layers = get_trainable_layers(detect_model(args.model, vram_gb=0), args.train_from)
    lora, routers, share = add_lora(model, layers, args.frac)
    print(f"LoRA: {sum(x.numel() for x in lora):,} parameters "
          f"({100 * share:.3f}% of the expert weights of {len(layers)} layers)", flush=True)

    router_lr = router_learning_rate(args.lr, 0.0)
    opt = torch.optim.AdamW(
        [{"params": lora, "scale": 1.0},
         {"params": routers, "scale": router_lr / args.lr}], lr=args.lr, weight_decay=args.wd)
    scaler = torch.amp.GradScaler(device.type, enabled=args.cuda)
    log = None
    if args.log_dir:
        os.makedirs(args.log_dir, exist_ok=True)
        log = open(os.path.join(args.log_dir, f"{args.tag}.jsonl"), "w", encoding="utf-8")

    def report(step):
        ppl = perplexity(model, evaluation, device, args.cuda)
        print(f"  [eval {step}] ppl={ppl:.4f}", flush=True)
        if log:
            log.write(json.dumps({"step": step, "eval_ppl": round(ppl, 4)}) + "\n")
            log.flush()

    report(0)
    warmup = max(1, int(args.steps * 0.05))
    for step in range(1, args.steps + 1):
        if step <= warmup:
            lr = args.lr * step / warmup
        else:
            progress = (step - warmup) / max(1, args.steps - warmup)
            lr = args.lr * (0.1 + 0.45 * (1 + math.cos(math.pi * progress)))
        for group in opt.param_groups:
            group["lr"] = lr * group["scale"]
        start = (step - 1) * args.microbatch
        b = batch([train[(start + j) % len(train)] for j in range(args.microbatch)], device)
        with torch.autocast(device.type, enabled=args.cuda):
            loss = model(**b, use_cache=False).loss
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        if step % 10 == 0 or step == args.steps:
            print(f"  step {step}/{args.steps} | loss {loss.item():.4f}", flush=True)
        if (args.eval_every and step % args.eval_every == 0) or step == args.steps:
            report(step)
    if log:
        log.close()


if __name__ == "__main__":
    main()
