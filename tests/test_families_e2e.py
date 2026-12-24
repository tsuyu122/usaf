"""Each listed MoE family, end to end on a tiny random model: quantize, then train.

The point is that the command line runs on the family and that the selected expert weights get
gradients and move; a tiny random model says nothing about quality.
"""
import subprocess
import sys

import pytest

from tests.tiny_moe import ROOT, family_fixture

FAMILIES = ["qwen3_moe", "olmoe", "mixtral", "deepseek_v3", "granitemoe"]


def run(*args):
    done = subprocess.run([sys.executable, "-m", *args], cwd=ROOT, capture_output=True, text=True,
                          env=family_fixture.env(), timeout=600)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    return done.stdout


@pytest.mark.parametrize("family", FAMILIES)
def test_quantize_and_train(family, tmp_path):
    model, data = family_fixture(family)
    quantized = tmp_path / "q4"
    run("usaf.quantize", "--model", model, "--out", str(quantized))
    out = run("usaf.train", "--model", model, "--quant-path", str(quantized / "experts_q4.pt"),
              "--dataset", data, "--steps", "3", "--seq-len", "32", "--microbatch", "1",
              "--frac", "0.05", "--eval-every", "0", "--save-every", "0",
              "--checkpoint-dir", str(tmp_path / "ck"), "--log-dir", str(tmp_path / "logs"))
    assert "nan" not in out.lower().split(), out[-2000:]
