"""A tiny MoE model, its 4-bit experts and a dataset, generated on demand.

The end-to-end tests used to point at a folder on one machine and were skipped
everywhere else, CI included. Set USAF_E2E to use a folder of your own.
"""
import atexit
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
from functools import cache, lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _tokenizer():
    """A character tokenizer whose ids fit the 128-row embedding."""
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    words = ["<pad>", "<unk>", "<eos>", *(chr(c) for c in range(32, 127))]
    tok = Tokenizer(models.WordLevel(
        {w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Split(Regex("."), "isolated")
    return PreTrainedTokenizerFast(
        tokenizer_object=tok, pad_token="<pad>", unk_token="<unk>",
        eos_token="<eos>")


_SHAPE = dict(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
              num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
              tie_word_embeddings=False)


def _config(family):
    import transformers as t

    if family == "qwen3_moe":
        return t.Qwen3MoeForCausalLM, t.Qwen3MoeConfig(
            head_dim=16, moe_intermediate_size=64, num_experts=8, num_experts_per_tok=2,
            decoder_sparse_step=1, mlp_only_layers=[], **_SHAPE)
    if family == "olmoe":
        return t.OlmoeForCausalLM, t.OlmoeConfig(
            num_experts=8, num_experts_per_tok=2, **{**_SHAPE, "intermediate_size": 64})
    if family == "mixtral":
        return t.MixtralForCausalLM, t.MixtralConfig(
            head_dim=16, num_local_experts=8, num_experts_per_tok=2,
            **{**_SHAPE, "intermediate_size": 64})
    if family == "deepseek_v3":
        # the first layer is dense, as in the real model
        return t.DeepseekV3ForCausalLM, t.DeepseekV3Config(
            moe_intermediate_size=64, n_routed_experts=8, num_local_experts=8,
            num_experts_per_tok=2, n_shared_experts=1, n_group=2, topk_group=2,
            first_k_dense_replace=1, ep_size=1, num_nextn_predict_layers=0, q_lora_rank=None,
            kv_lora_rank=16, qk_nope_head_dim=8, qk_rope_head_dim=8, v_head_dim=16,
            # as in the real model: one key/value head per query head
            **{**_SHAPE, "num_key_value_heads": 4})
    if family == "granitemoe":
        return t.GraniteMoeForCausalLM, t.GraniteMoeConfig(
            num_experts=8, num_experts_per_tok=2, **{**_SHAPE, "intermediate_size": 64})
    raise ValueError(family)


@cache
def family_fixture(family):
    """(model folder, dataset) for a tiny random model of the family."""
    import torch

    out = tempfile.mkdtemp(prefix=f"usaf-{family}-")
    atexit.register(shutil.rmtree, out, ignore_errors=True)
    cls, cfg = _config(family)
    model = os.path.join(out, "model")
    state = torch.random.get_rng_state()
    torch.manual_seed(0)
    cls(cfg).to(torch.float16).save_pretrained(model)
    torch.random.set_rng_state(state)
    _tokenizer().save_pretrained(model)
    return model, _dataset(out)


family_fixture.env = lambda: {**os.environ, "PYTHONPATH": str(ROOT)}


def _dataset(out):
    rng = random.Random(0)
    path = os.path.join(out, "data.jsonl")
    with open(path, "w", encoding="utf-8") as f:
        for _ in range(60):
            start = rng.randrange(100)
            ids = [(start + 3 * i) % 128 for i in range(32)]
            f.write(json.dumps({"input_ids": ids, "labels": ids}) + "\n")
    return path


@lru_cache(maxsize=1)
def fixtures_dir() -> str:
    own = os.environ.get("USAF_E2E")
    if own:
        return own

    import torch
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    out = tempfile.mkdtemp(prefix="usaf-e2e-")
    atexit.register(shutil.rmtree, out, ignore_errors=True)
    cfg = Qwen3MoeConfig(
        vocab_size=128, hidden_size=64, intermediate_size=128,
        moe_intermediate_size=64, num_hidden_layers=4, num_attention_heads=4,
        num_key_value_heads=2, head_dim=16, num_experts=8,
        num_experts_per_tok=2, max_position_embeddings=128,
        decoder_sparse_step=1, mlp_only_layers=[], tie_word_embeddings=False)
    model = os.path.join(out, "tiny-moe")
    state = torch.random.get_rng_state()
    torch.manual_seed(0)
    Qwen3MoeForCausalLM(cfg).to(torch.float16).save_pretrained(model)
    torch.random.set_rng_state(state)
    _tokenizer().save_pretrained(model)

    rng = random.Random(0)
    with open(os.path.join(out, "data.jsonl"), "w", encoding="utf-8") as f:
        for _ in range(60):
            start = rng.randrange(100)
            ids = [(start + 3 * i) % 128 for i in range(32)]
            f.write(json.dumps({"input_ids": ids, "labels": ids}) + "\n")

    subprocess.run(
        [sys.executable, "-m", "usaf.quantize", "--model", model,
         "--out", os.path.join(out, "tiny-moe-q4")],
        cwd=ROOT, check=True, capture_output=True,
        env={**os.environ, "PYTHONPATH": str(ROOT)})
    return out
