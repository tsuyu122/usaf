"""Text goes in, and what comes out is a dataset the trainer accepts as it is."""
import json

import pytest

from tools.prepare_dataset import main
from usaf.train import _load_dataset


class _Tok:
    eos_token_id = 0

    def __call__(self, text, add_special_tokens=True):
        assert add_special_tokens is False
        return {"input_ids": [ord(c) for c in text]}


def _rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_the_trainer_loads_the_output(tmp_path):
    src = tmp_path / "a.txt"
    src.write_text("abcdefgh" * 100, encoding="utf-8")
    out, ev = tmp_path / "data.jsonl", tmp_path / "eval.jsonl"
    main(["--model", "x", "--input", str(src), "--out", str(out), "--eval-out", str(ev),
          "--seq-len", "16"], tokenizer=_Tok())

    train, held_out = _rows(out), _rows(ev)
    assert (len(train), len(held_out)) == (45, 5)
    assert all(len(r["input_ids"]) == 16 and r["labels"] == r["input_ids"]
               for r in train + held_out)
    assert sum(len(part) for part in _load_dataset(str(out), 16)) == 45


def test_files_are_joined_with_the_end_token(tmp_path):
    for name in "ab":
        (tmp_path / f"{name}.txt").write_text(name * 3, encoding="utf-8")
    out = tmp_path / "data.jsonl"
    main(["--model", "x", "--input", str(tmp_path / "a.txt"), str(tmp_path / "b.txt"),
          "--out", str(out), "--seq-len", "8"], tokenizer=_Tok())
    assert _rows(out)[0]["input_ids"] == [97, 97, 97, 0, 98, 98, 98, 0]


def test_too_little_text_is_refused_and_writes_nothing(tmp_path):
    src = tmp_path / "a.txt"
    src.write_text("short", encoding="utf-8")
    out = tmp_path / "data.jsonl"
    with pytest.raises(SystemExit, match="not enough text"):
        main(["--model", "x", "--input", str(src), "--out", str(out)], tokenizer=_Tok())
    assert not out.exists()
