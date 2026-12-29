"""Small comparison of USAF, its two controls and LoRA on one model, on CPU.

Prepares the inputs and runs the four arms with the same data, layers, step
count and seeds:

    python benchmarks/baselines_small.py --model <granite folder> --work <scratch folder>

Data is the source of the Python standard library of the interpreter running
this script: training blocks come from one set of modules, evaluation blocks
from another, so no download is needed beyond the model.

USAF trains on top of a 4-bit copy of the expert weights. So that every arm
starts from the same weights, LoRA runs on a copy of the model whose experts
went through that quantization and whose other weights are rounded to fp16.

The USAF arms go through ``--trainer``, which makes ``F.linear`` compute in
fp32 and return fp16. The trainer is fp16 only, and fp16 matmul in the backward
pass is hundreds of times slower than fp32 on CPU, which would not fit any
budget. Weights, updates and checkpoints stay as the trainer makes them."""
import argparse
import importlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TRAIN_MODULES = ["argparse", "collections", "difflib", "inspect", "logging", "pathlib",
                 "subprocess", "tarfile", "zipfile", "typing"]
EVAL_MODULES = ["configparser", "dataclasses", "shutil", "textwrap"]


def trainer_with_fp32_matmul(argv):
    """Run ``usaf.train`` with fp16 matrix products computed in fp32."""
    import torch
    import torch.nn.functional as functional

    linear = functional.linear

    def linear_fp32(x, weight, bias=None):
        if x.dtype != torch.float16:
            return linear(x, weight, bias)
        return linear(x.float(), weight.float(), None if bias is None else bias.float()).half()

    functional.linear = linear_fp32
    from usaf.train import main as train_main

    train_main(argv)


def blocks(tokenizer, modules, seq_len, limit):
    out = []
    for name in modules:
        module = importlib.import_module(name)
        ids = tokenizer(Path(module.__file__).read_text(encoding="utf-8"),
                        add_special_tokens=False)["input_ids"]
        mine = [ids[i:i + seq_len] for i in range(0, len(ids) - seq_len + 1, seq_len)]
        out.extend(mine[:limit])
    return out


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for ids in rows:
            f.write(json.dumps({"input_ids": ids, "labels": ids}) + "\n")


def prepare(args, work):
    """Write train.jsonl, eval.jsonl, the q4 experts and the model copy for LoRA."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from usaf.quantization import dequantize_4bit

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    train = blocks(tokenizer, TRAIN_MODULES, args.seq_len, 14)
    evaluation = blocks(tokenizer, EVAL_MODULES, args.seq_len, 4)
    write_jsonl(work / "train.jsonl", train)
    write_jsonl(work / "eval.jsonl", evaluation)
    print(f"data: {len(train)} training blocks, {len(evaluation)} evaluation blocks "
          f"of {args.seq_len} tokens")

    q4 = work / "q4" / "experts_q4.pt"
    if not q4.exists():
        subprocess.run([sys.executable, "-m", "usaf.quantize", "--model", args.model,
                        "--out", str(q4.parent)], cwd=ROOT, check=True)
    copy = work / "model-from-q4"
    if not (copy / "config.json").exists():
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16)
        params = dict(model.named_parameters())
        for name, entry in torch.load(q4, weights_only=True).items():
            params[name].data.copy_(dequantize_4bit(
                entry["q"], entry["s"], entry["z"], entry["shape"], group_size=128))
        model.save_pretrained(copy)
        tokenizer.save_pretrained(copy)
    return q4, copy


def run(command, log):
    print("$ " + " ".join(command), file=log, flush=True)
    start = time.time()
    subprocess.run(command, cwd=ROOT, check=True, stdout=log, stderr=subprocess.STDOUT,
                   env={**os.environ, "PYTHONUNBUFFERED": "1"})
    print(f"wall time: {time.time() - start:.0f}s", file=log, flush=True)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--trainer"]:
        return trainer_with_fp32_matmul(argv[1:])
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--microbatch", type=int, default=2)
    p.add_argument("--train-from", type=int, default=20)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--frac", type=float, default=0.005)
    p.add_argument("--reselect-every", type=int, default=15)
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--arms", nargs="+", default=["usaf", "random", "router", "lora"])
    args = p.parse_args(argv)

    work = Path(args.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    q4, copy = prepare(args, work)
    shared = ["--dataset", str(work / "train.jsonl"), "--eval-file", str(work / "eval.jsonl"),
              "--seq-len", str(args.seq_len), "--microbatch", str(args.microbatch),
              "--steps", str(args.steps), "--train-from", str(args.train_from),
              "--lr", str(args.lr), "--frac", str(args.frac),
              "--eval-every", str(args.steps // 2)]
    selection = {"usaf": "importance", "random": "random", "router": "none"}
    for seed in args.seeds:
        for arm in args.arms:
            out = work / f"{arm}-seed{seed}"
            out.mkdir(exist_ok=True)
            if arm == "lora":
                command = [sys.executable, "tools/baseline_lora.py", "--model", str(copy),
                           *shared, "--seed", str(seed), "--log-dir", str(out), "--tag", arm]
            else:
                command = [sys.executable, __file__, "--trainer", "--model", args.model,
                           "--quant-path", str(q4), "--selection", selection[arm], *shared,
                           "--seed", str(seed), "--reselect-every", str(args.reselect_every),
                           "--save-every", str(args.steps * 2), "--no-cuda",
                           "--checkpoint-dir", str(out / "ck"), "--log-dir", str(out),
                           "--tag", arm]
            with open(out / "run.log", "w", encoding="utf-8") as log:
                run(command, log)
            last = [x for x in (out / "run.log").read_text(encoding="utf-8").splitlines()
                    if "[eval" in x or x.startswith("wall time")]
            print(f"{arm} seed {seed}: {' | '.join(x.strip() for x in last)}", flush=True)


if __name__ == "__main__":
    main()
