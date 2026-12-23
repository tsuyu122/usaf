"""Defects that reached a published run, checked end to end on the tiny model."""
import contextlib
import io

import pytest
import torch

from tests.tiny_moe import fixtures_dir
from usaf.moe_loader import TopKImportanceStore
from usaf.quantization import dequantize_4bit


def _train(out, *extra, steps=8):
    from usaf.train import main
    root = fixtures_dir()
    argv = [
        "--model", f"{root}/tiny-moe", "--quant-path",
        f"{root}/tiny-moe-q4/experts_q4.pt", "--dataset", f"{root}/data.jsonl",
        "--seq-len", "32", "--microbatch", "1", "--steps", str(steps),
        "--lr", "1e-3", "--frac", "0.05", "--train-from", "2",
        "--checkpoint-dir", str(out), "--log-dir", "", "--save-every", "0",
        "--no-cuda", *extra]
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        main(argv)
    return log.getvalue(), torch.load(out / "sparse_final.pt", weights_only=True)


def test_eval_and_reselection_run_with_the_frozen_cache(tmp_path):
    log, _ = _train(tmp_path, "--eval-every", "4", "--reselect-every", "4")
    assert "Frozen cache: layers 0..1" in log
    assert "[eval 8] ppl=" in log
    assert "[reselect step 8]" in log


def test_reselection_leaves_nothing_trained_outside_the_checkpoint(
        tmp_path, monkeypatch):
    from usaf import moe_loader

    caches = []
    init = moe_loader.QuantizedExpertCache.__init__

    def spy(self, *a, **k):
        init(self, *a, **k)
        caches.append(self)

    monkeypatch.setattr(moe_loader.QuantizedExpertCache, "__init__", spy)
    _, ck = _train(tmp_path, "--reselect-every", "2", "--eval-every", "0")
    q = torch.load(f"{fixtures_dir()}/tiny-moe-q4/experts_q4.pt",
                   weights_only=True)
    checked = 0
    for name, active in ck["active_idx"].items():
        module, param = name.rsplit(".", 1)
        live = caches[-1]._resident[module][param].reshape(-1)
        e = q[name]
        base = dequantize_4bit(e["q"], e["s"], e["z"], e["shape"],
                               group_size=128).reshape(-1)
        changed = (live != base).nonzero().reshape(-1)
        assert torch.isin(changed, active).all(), name
        checked += changed.numel()
    assert checked


def test_router_step_does_not_depend_on_the_loss_scale(tmp_path, monkeypatch):
    """The router gradient has to be unscaled like the expert gradient."""
    _, ck = _train(tmp_path, "--router-lr", "0.01", "--wd", "0",
                   "--eval-every", "0", "--reselect-every", "0", steps=1)
    from safetensors.torch import load_file
    base = load_file(f"{fixtures_dir()}/tiny-moe/model.safetensors")
    step = max((v - base[k]).abs().max().item()
               for k, v in ck["routers"].items())
    # Scaled by 4096 the gates move by hundredths; unscaled they barely move.
    assert step < 1e-3


def test_resume_restores_the_router(tmp_path):
    args = ("--router-lr", "0.1", "--eval-every", "0", "--reselect-every", "0")
    _, first = _train(tmp_path / "a", *args, steps=4)
    resumed, second = _train(
        tmp_path / "b", *args, "--resume",
        str(tmp_path / "a" / "sparse_final.pt"), "--router-lr", "1e-30",
        steps=5)
    assert "Router gates restored: 2" in resumed
    for name, value in first["routers"].items():
        assert torch.equal(second["routers"][name], value), name


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_importance_adds_up_over_samples(order):
    store = TopKImportanceStore({"m": (1, 100)}, frac=0.02)
    samples = [torch.zeros(100), torch.zeros(100)]
    samples[0][10], samples[0][11] = 9.0, 1.0
    samples[1][20], samples[1][11] = 5.0, 1.0
    for i in order:
        store.add("m", 0, samples[i])
    assert set(store.select()["m"].tolist()) == {10, 20}


def test_random_selection_is_a_fixed_control_evaluated_from_step_0(tmp_path):
    held_out = tmp_path / "held.jsonl"
    with open(f"{fixtures_dir()}/data.jsonl", encoding="utf-8") as f:
        held_out.write_text("".join(list(f)[:8]), encoding="utf-8")
    common = ("--eval-every", "4", "--reselect-every", "4",
              "--eval-file", str(held_out))
    log, ck = _train(tmp_path / "r", "--selection", "random", *common)
    _, chosen = _train(tmp_path / "i", *common)
    assert "Evaluation: 8 samples" in log
    assert "[eval 0] ppl=" in log
    assert "[reselect step" not in log
    for name, idx in ck["active_idx"].items():
        assert idx.numel() == chosen["active_idx"][name].numel()
        assert idx.unique().numel() == idx.numel()
        assert not torch.equal(idx.sort().values,
                               chosen["active_idx"][name].sort().values)


def test_an_updated_expert_reaches_the_next_forward():
    """The pinned host buffer used to keep the first values it ever saw."""
    from usaf.moe_loader import QuantizedExpertCache
    from usaf.quantization import quantize_4bit

    name = "model.layers.0.mlp.experts"
    w = torch.randn(2, 8, 8)
    q, s, z, shape = quantize_4bit(w, group_size=8)
    cache = QuantizedExpertCache(
        {f"{name}.gate_up_proj": {"q": q, "s": s, "z": z, "shape": shape}},
        torch.device("cpu"), max_cached=1, group_size=8)
    cache.make_resident({0})
    before = cache.get_expert_weights(name)["gate_up_proj"].detach().clone()
    cache.evict_all()
    cache.apply_resident_overlays(
        {f"{name}.gate_up_proj": torch.tensor([0])},
        {f"{name}.gate_up_proj": torch.nn.Parameter(torch.tensor([7.0]))})
    after = cache.get_expert_weights(name)["gate_up_proj"].detach()
    assert before.reshape(-1)[0] != 7.0
    assert after.reshape(-1)[0] == 7.0


def test_a_large_export_is_sharded_and_loads_back(tmp_path):
    from safetensors.torch import save_file
    from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

    from usaf.export_hf import _save_sharded

    cfg = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                      num_hidden_layers=2, num_attention_heads=2,
                      tie_word_embeddings=False)
    model = LlamaForCausalLM(cfg)
    cfg.save_pretrained(tmp_path)
    _save_sharded(model.state_dict(), str(tmp_path), save_file, max_bytes=2000)
    assert len(list(tmp_path.glob("model-*.safetensors"))) > 1
    back = AutoModelForCausalLM.from_pretrained(tmp_path)
    for name, value in model.state_dict().items():
        assert torch.equal(back.state_dict()[name].float(), value.float()), name


def test_router_only_control_trains_no_expert_weight(tmp_path):
    log, ck = _train(tmp_path / "n", "--selection", "none", "--steps", "6",
                     "--eval-every", "3", "--reselect-every", "3")
    assert all(idx.numel() == 0 for idx in ck["active_idx"].values())
