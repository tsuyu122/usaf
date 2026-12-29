"""The trainer replays layers by hand, so dropout has to be off.

``from_config`` leaves a model in training mode. With a config that sets
``attention_dropout`` (GraniteMoe does), the frozen cache stored randomly
perturbed activations, the backward re-ran each layer with a different mask from
the forward, and two evaluations of the same weights gave different numbers.
"""
import json

import pytest
import torch

pytest.importorskip("transformers")

from tests.tiny_moe import family_fixture  # noqa: E402

from usaf.expert_loading import _load_model  # noqa: E402
from usaf.model_factory import detect_model  # noqa: E402
from usaf.train import TrainConfig  # noqa: E402


@pytest.fixture(scope="module")
def granite(tmp_path_factory):
    model, _ = family_fixture("granitemoe")
    out = tmp_path_factory.mktemp("dropout")
    import shutil
    shutil.copytree(model, out / "model")
    path = out / "model" / "config.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    config["attention_dropout"] = 0.5
    path.write_text(json.dumps(config), encoding="utf-8")
    from usaf.quantize import main as quantize
    quantize(["--model", str(out / "model"), "--out", str(out / "q4")])
    return str(out / "model"), str(out / "q4" / "experts_q4.pt")


def test_the_loaded_model_is_in_eval_mode(granite):
    model_path, quant_path = granite
    config = TrainConfig(model_path=model_path, dataset_path="", quant_path=quant_path)
    moe = detect_model(model_path, vram_gb=0)
    model = _load_model(config, moe, torch.device("cpu"), {3})[0]
    assert not model.training
    assert not any(m.training for m in model.modules())
