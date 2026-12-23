"""The LoRA baseline trains on the tiny model and touches nothing but its own weights."""
import torch
from transformers import GraniteMoeConfig, GraniteMoeForCausalLM

from tests.tiny_moe import fixtures_dir
from tools.baseline_lora import add_lora, main


def test_lora_baseline_runs_and_reports_perplexity(tmp_path, capsys):
    root = fixtures_dir()
    main(["--model", f"{root}/tiny-moe", "--dataset", f"{root}/data.jsonl",
          "--eval-file", f"{root}/data.jsonl", "--seq-len", "32", "--microbatch", "1",
          "--steps", "4", "--eval-every", "2", "--lr", "1e-2", "--train-from", "2",
          "--log-dir", str(tmp_path)])
    out = capsys.readouterr().out
    assert "[eval 0] ppl=" in out and "[eval 4] ppl=" in out
    assert len((tmp_path / "lora.jsonl").read_text().splitlines()) == 3


def test_lora_starts_as_the_base_model_and_only_adds_its_own_weights():
    model = GraniteMoeForCausalLM(GraniteMoeConfig(
        vocab_size=64, hidden_size=32, intermediate_size=16, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, num_local_experts=4,
        num_experts_per_tok=2)).eval()
    ids = torch.arange(16).unsqueeze(0)
    with torch.no_grad():
        before = model(ids).logits
    lora, routers, share = add_lora(model, [1], 0.005)
    with torch.no_grad():
        assert torch.allclose(model(ids).logits, before)
    assert lora and len(routers) == 1
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    assert trainable == {id(p) for p in lora + routers}
