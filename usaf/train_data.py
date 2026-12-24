"""Reading datasets, checkpoints to resume from and quantized weight files."""
import json
import os

import torch


def _check_resume_path(resume_path: str) -> str:
    """Validate an explicit --resume path, or return None when unused.

    The path used to be guarded by os.path.exists, so a typo silently started a
    fresh run from step zero and exited 0. On a long run that is hours of GPU
    time discarded, and the log still read "Starting training..." as if
    nothing were wrong.
    """
    if not resume_path:
        return None
    if os.path.isdir(resume_path):
        raise SystemExit(
            f"--resume takes a checkpoint file, not a directory: {resume_path}"
        )
    if not os.path.exists(resume_path):
        raise SystemExit(
            f"checkpoint not found: {resume_path}\n"
            f"  Checkpoints are written to --checkpoint-dir as "
            f"sparse_step-N.pt. Refusing to start from scratch."
        )
    return resume_path


def _apply_resume_overlays(resume_ckpt: dict, cache) -> dict[str, torch.Tensor]:
    """Scatter the trained weights from a checkpoint into the expert cache.

    Returns the active index map, which the training path needs as well.

    --eval-only used to skip this entirely: it ran the benchmark and returned
    before the resume block, so a model that had been trained down to a loss of
    1.37 benchmarked to exactly the same perplexity as the untouched base, and
    the report said so with a straight face. Evaluating a checkpoint you did not
    apply is worse than not evaluating at all.
    """
    active_idx = {k: v.to(torch.long) for k, v in resume_ckpt["active_idx"].items()}
    for fname, vals in resume_ckpt["masters"].items():
        p = torch.nn.Parameter(vals.float(), requires_grad=False)
        cache.overlays[fname] = (active_idx[fname].reshape(-1).to(torch.long), p)
    return active_idx


def _restore_routers(resume_ckpt: dict, params: dict) -> int:
    """Copy the trained router gates of a checkpoint over the loaded ones.

    ``params`` maps name to live parameter. A checkpoint gate with nowhere to
    go is an error: skipping it would silently run the untrained gate.
    """
    saved = resume_ckpt.get("routers") or {}
    missing = [n for n in saved if n not in params]
    if missing:
        raise SystemExit(
            f"checkpoint has trained routers this run does not hold: "
            f"{missing[:3]}. Use the same model and --train-from."
        )
    with torch.no_grad():
        for name, value in saved.items():
            params[name].copy_(value.to(params[name].device, params[name].dtype))
    return len(saved)


def _load_eval_file(path: str, seq_len: int) -> list[dict]:
    """Every sample of a held-out JSONL, in file order."""
    with open(path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    good = [r for r in rows if len(r["input_ids"]) == seq_len]
    if not good:
        raise SystemExit(f"--eval-file: no line of {path} has {seq_len} tokens")
    return good


def _validate_quant_weights(q_dict: dict, expected: dict[str, tuple], path: str) -> None:
    """Refuse a quantized file that does not describe this model.

    The expert parameters are cleared and refilled straight from the cache, and
    the training shapes are taken from the q4 file rather than from the model,
    so a file belonging to a different MoE loads without complaint: pointing
    tiny-moe at the Mixtral experts_q4.pt trained to a plausible loss while
    running on entirely the wrong weights, and reported success. Every tensor
    the model expects has to be present, at the shape the model has.
    """
    problems: list[str] = []
    for name, shape in expected.items():
        entry = q_dict.get(name)
        if entry is None:
            problems.append(f"{name}: not in the quantized file")
            continue
        got = tuple(entry["shape"]) if isinstance(entry, dict) else tuple(entry[3])
        if got != tuple(shape):
            problems.append(f"{name}: quantized {got}, model has {tuple(shape)}")
    if not problems:
        return
    shown = "\n".join(f"  {p}" for p in problems[:8])
    more = f"\n  ... and {len(problems) - 8} more" if len(problems) > 8 else ""
    raise SystemExit(
        f"quantized weights do not match the model: {path}\n{shown}{more}\n"
        "  Quantize this model before training it, or point --quant-path at "
        "the file that belongs to it."
    )


def _resolve_quant_path(quant_path: str, model_name: str) -> str:
    """Work out which file holds the quantized expert weights.

    --quant-path names a file, but a directory is the natural thing to pass and
    torch.load reports a directory as "PermissionError: [Errno 13] Permission
    denied", which reads like a lock rather than a wrong path. Accept the
    directory form, and say exactly what is expected when nothing is there.
    """
    if not quant_path:
        # usaf.quantize writes <model>-q4/ beside the model, so look there, not in the cwd.
        _mp = os.path.abspath(model_name)
        quant_path = os.path.join(os.path.dirname(_mp),
                                 os.path.basename(_mp) + "-q4",
                                 "experts_q4.pt")
    if os.path.isdir(quant_path):
        quant_path = os.path.join(quant_path, "experts_q4.pt")
    if not os.path.exists(quant_path):
        raise SystemExit(
            f"quantized weights not found: {quant_path}\n"
            f"  --quant-path takes the experts_q4.pt file, or the directory "
            f"containing it. Quantize the model first."
        )
    return quant_path


def _load_dataset(path: str, seq_len: int):
    """Load a JSONL dataset of tokenized sequences.

    Every way this can go wrong used to surface somewhere else entirely: a
    missing file was treated the same as an empty one, malformed lines were
    dropped without a word, and rows whose input_ids was not a list raised
    "TypeError: object of type str has no len()". An empty result then produced
    "ZeroDivisionError: integer modulo by zero" from the progress bar several
    hundred lines later. Each failure is now reported where it happens.
    """
    import random as _random

    if not os.path.exists(path):
        raise SystemExit(f"dataset not found: {path}")

    samples = []
    bad_json = 0
    wrong_len = 0
    malformed = 0
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                s = json.loads(line)
            except json.JSONDecodeError:
                bad_json += 1
                if bad_json <= 3:
                    print(f"  {path}:{lineno}: not valid JSON, skipping")
                continue
            ids = s.get("input_ids") if isinstance(s, dict) else None
            if not isinstance(ids, list):
                malformed += 1
                if malformed <= 3:
                    print(f"  {path}:{lineno}: input_ids is not a list, skipping")
                continue
            if len(ids) != seq_len:
                wrong_len += 1
                continue
            samples.append(s)

    if bad_json > 3:
        print(f"  {path}: {bad_json} unparseable lines in total")
    if malformed > 3:
        print(f"  {path}: {malformed} lines without a list of input_ids in total")

    if not samples:
        raise SystemExit(
            f"no usable sample in {path}: {len(samples)} of the lines are exactly "
            f"{seq_len} token ids. Fix --seq-len, or regenerate the dataset."
        )
    if wrong_len:
        print(f"  {wrong_len} line(s) skipped: not exactly {seq_len} tokens")

    _random.seed(42)
    _random.shuffle(samples)

    n_train = max(1, len(samples) - 20)
    return samples[:n_train], samples[n_train:n_train+10], samples[n_train+10:n_train+20]
