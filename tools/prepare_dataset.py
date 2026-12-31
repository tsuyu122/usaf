"""Turn plain text files into the tokenized JSONL that ``usaf --dataset`` reads.

    python tools/prepare_dataset.py --model <model> --input corpus.txt \
        --out data.jsonl --eval-out eval.jsonl

The files are tokenized with the model's own tokenizer, joined with the end-of-text token
between them, and cut into blocks of exactly ``--seq-len`` tokens. The last incomplete block
is dropped. Labels are a copy of the ids; the trainer does the shift.
"""
import argparse
import json
from pathlib import Path


def make_blocks(texts, tokenizer, seq_len):
    """Tokenize ``texts`` and return consecutive blocks of exactly ``seq_len`` ids."""
    ids = []
    for text in texts:
        ids.extend(tokenizer(text, add_special_tokens=False)["input_ids"])
        if tokenizer.eos_token_id is not None:
            ids.append(tokenizer.eos_token_id)
    return [ids[i:i + seq_len] for i in range(0, len(ids) - seq_len + 1, seq_len)]


def write_jsonl(path, blocks):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for ids in blocks:
            f.write(json.dumps({"input_ids": ids, "labels": ids}) + "\n")


def main(argv=None, tokenizer=None):
    p = argparse.ArgumentParser(description="Tokenize text files into a USAF dataset.")
    p.add_argument("--model", required=True, help="model folder or HuggingFace id, for its tokenizer")
    p.add_argument("--input", required=True, nargs="+", help="UTF-8 text files")
    p.add_argument("--out", required=True, help="training JSONL to write")
    p.add_argument("--eval-out", help="held-out JSONL to write, taken from the end of the text")
    p.add_argument("--eval-fraction", type=float, default=0.1, help="share of blocks for --eval-out")
    p.add_argument("--seq-len", type=int, default=512, help="must match usaf --seq-len")
    args = p.parse_args(argv)

    if args.seq_len < 2:
        p.error("--seq-len must be at least 2")
    if not 0 < args.eval_fraction < 1:
        p.error("--eval-fraction must be between 0 and 1")
    missing = [f for f in args.input if not Path(f).is_file()]
    if missing:
        p.error(f"input file not found: {', '.join(missing)}")

    if tokenizer is None:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model)

    texts = [Path(f).read_text(encoding="utf-8") for f in args.input]
    train = make_blocks(texts, tokenizer, args.seq_len)
    held_out = []
    if args.eval_out:
        n_eval = max(1, int(len(train) * args.eval_fraction))
        train, held_out = train[:-n_eval], train[-n_eval:]
    if not train:
        raise SystemExit(f"not enough text for blocks of {args.seq_len} tokens: "
                         "add more text or lower --seq-len")

    write_jsonl(args.out, train)
    print(f"{args.out}: {len(train)} blocks of {args.seq_len} tokens")
    if args.eval_out:
        write_jsonl(args.eval_out, held_out)
        print(f"{args.eval_out}: {len(held_out)} blocks of {args.seq_len} tokens")


if __name__ == "__main__":
    main()
