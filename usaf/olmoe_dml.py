"""DML-safe forward replacements for OLMoE MoE operations.

Avoids scatter-based ops (one_hot, topk, index_add/index_select) that trigger
DML "partially modified dimensions" errors by using dense masked computation.

OLMoE's experts have the same fused layout as Mixtral's (gate_up_proj and
down_proj, one row per expert), so the expert loop, including the sparse
gradient capture, is the Mixtral one. Only the router differs.
"""
import torch
import torch.nn.functional as F

from usaf.mixtral_dml import dml_mixtral_experts_forward as dml_experts_forward


def dml_moe_block_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """MoE block without topk in the gradient path and without one_hot."""
    batch_size, sequence_length, hidden_dim = hidden_states.shape
    hs = hidden_states.view(-1, hidden_dim)

    router = self.gate
    router_logits = F.linear(hs, router.weight)
    router_probs = F.softmax(router_logits, dtype=torch.float, dim=-1)

    with torch.no_grad():
        top_val, _ = torch.topk(router_probs, router.top_k, dim=-1)
        thresh = top_val[:, -1:].clone()
        mask = (router_probs >= thresh).to(router_probs.dtype)

    weights = router_probs * mask
    if router.norm_topk_prob:
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-9)
    weights = weights.to(hidden_states.dtype)

    final = self.experts(hs, dense_weights=weights)
    return final.view(batch_size, sequence_length, hidden_dim)


def unpatch_olmoe_for_dml():
    """Put the original OLMoE forwards back; see patch_qwen3moe_for_dml."""
    from transformers.models.olmoe import modeling_olmoe
    for cls in (modeling_olmoe.OlmoeExperts,
                modeling_olmoe.OlmoeSparseMoeBlock):
        if getattr(cls, "_usaf_original", None):
            cls.forward = cls._usaf_original
            del cls._usaf_original
    return modeling_olmoe


def patch_olmoe_for_dml():
    """Applies DML-safe forwards (affects all model instances).

    The originals are kept so unpatch_olmoe_for_dml() can restore them.
    """
    from transformers.models.olmoe import modeling_olmoe
    for cls in (modeling_olmoe.OlmoeExperts,
                modeling_olmoe.OlmoeSparseMoeBlock):
        if not hasattr(cls, "_usaf_original"):
            cls._usaf_original = cls.forward
    modeling_olmoe.OlmoeExperts.forward = dml_experts_forward
    modeling_olmoe.OlmoeSparseMoeBlock.forward = dml_moe_block_forward
    return modeling_olmoe
