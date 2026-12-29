"""The model replayed one layer at a time, forward and backward by hand.

Running the layers separately is what lets the expert cache be emptied after
each one, so memory holds one layer of experts instead of the whole model.
"""
import torch
import torch.nn as nn

from usaf.layer_replay import _DecoderAdapter, embedding_scale, scaled_embedding, scaled_logits


class Replay:
    """The pieces of one loaded model, plus the outputs of its frozen layers.

    Layers ``0..detach_at`` are frozen: their output comes from ``frozen_cache``
    (training samples) or ``eval_hidden`` (evaluation samples) when present,
    and is computed otherwise.
    """

    def __init__(self, cache, device, layers, embed, rotary, norm_fn, lm_head,
                 model_cfg, n_layers, detach_at):
        self.cache = cache
        self.device = device
        self.layers = layers
        self.rotary = rotary
        self.norm_fn = norm_fn
        self.lm_head = lm_head
        self.model_cfg = model_cfg
        self.n_layers = n_layers
        self.detach_at = detach_at
        self.frozen_cache = None
        self.eval_hidden: dict[int, torch.Tensor] = {}

        # GraniteMoe scales embeddings by embedding_multiplier outside the Embedding module;
        # replaying the stack without it trains a different function.
        mult = embedding_scale(model_cfg)
        if mult != 1.0:
            print(f'  embedding_multiplier: {mult} (HF applies it before layer 0)')
        self.embedded = scaled_embedding(embed, model_cfg)

    def prelude(self, input_ids):
        hidden = self.embedded(input_ids)
        s_len = hidden.shape[1]
        pos_ids = torch.arange(s_len, device=self.device).unsqueeze(0)
        # The adapter builds the rotary (one per layer type). The mask uses the run dtype.
        dt = hidden.dtype
        mask = torch.triu(
            torch.full((s_len, s_len), torch.finfo(dt).min, device=self.device, dtype=dt),
            diagonal=1).unsqueeze(0).unsqueeze(0)
        adapter = _DecoderAdapter(self.layers, self.rotary, self.model_cfg, hidden, pos_ids, mask)
        return hidden, pos_ids, adapter, mask

    def hidden_at_detach(self, sample, adapter, hidden, pos_ids):
        """Output of the frozen layers for one sample, cached when possible."""
        if self.frozen_cache is not None and "_fidx" in sample:
            from usaf.frozen_cache import get_hidden
            return get_hidden(self.frozen_cache, sample["_fidx"], self.device).to(hidden.dtype)
        if id(sample) in self.eval_hidden:
            return self.eval_hidden[id(sample)].to(self.device)
        for i in range(self.detach_at + 1):
            hidden = adapter.call(i, hidden, pos_ids)
        return hidden

    def head_loss(self, hidden, labels):
        logits = scaled_logits(self.lm_head, self.model_cfg, hidden, self.norm_fn)
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        # ignore_index=-100 is required: chat datasets mask their prompt tokens with it.
        return nn.functional.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1), ignore_index=-100)

    def fwd_bwd_imp(self, sample):
        """Forward and backward of one sample, for the importance passes.

        The expert gradients are captured by hooks that only fire if the
        backward walks back through the decoder layers, so each layer is re-run
        in reverse from its stored input with the incoming gradient.
        """
        ids = torch.tensor([sample["input_ids"]], dtype=torch.long).to(self.device)
        lbl = torch.tensor([sample["labels"]], dtype=torch.long).to(self.device)
        hidden, pos_ids, ad, mask = self.prelude(ids)
        # no_grad: a graph here would pin every layer's expert weights at once.
        xs_imp = []
        with torch.no_grad():
            hidden = self.hidden_at_detach(sample, ad, hidden, pos_ids)
            for i in range(self.detach_at + 1, self.n_layers):
                xs_imp.append(hidden)
                hidden = ad.call(i, hidden, pos_ids)
        self.cache.evict_all()
        h_last = hidden.detach().requires_grad_(True)
        loss = self.head_loss(h_last, lbl)
        loss.backward()
        self._backward_layers(ad, pos_ids, xs_imp, h_last.grad)
        return loss.item()

    def fwd_bwd(self, batch, loss_scale):
        """Forward and backward of a training microbatch; returns the unscaled loss.

        The captured gradients accumulate in the store the expert modules point
        at, scaled by ``loss_scale`` so fp16 does not underflow.
        """
        ids = torch.stack([torch.tensor(s["input_ids"], dtype=torch.long) for s in batch]).to(self.device)
        lbl = torch.stack([torch.tensor(s["labels"], dtype=torch.long) for s in batch]).to(self.device)
        hidden, pos_ids, ad, mask = self.prelude(ids)

        with torch.no_grad():
            if self.frozen_cache is not None and all("_fidx" in s for s in batch):
                from usaf.frozen_cache import get_hidden
                hidden = torch.cat(
                    [get_hidden(self.frozen_cache, s["_fidx"], self.device) for s in batch],
                    dim=0).to(hidden.dtype)
            else:
                for i in range(self.detach_at + 1):
                    hidden = ad.call(i, hidden, pos_ids)
            self.cache.evict_all()
            xs = []
            for i in range(self.detach_at + 1, self.n_layers):
                xs.append(hidden)
                hidden = ad.call(i, hidden, pos_ids)
            self.cache.evict_all()

        h_last = hidden.detach().requires_grad_(True)
        loss = self.head_loss(h_last, lbl)
        (loss * loss_scale).backward()
        self._backward_layers(ad, pos_ids, xs, h_last.grad)
        return loss.item()

    def _backward_layers(self, adapter, pos_ids, inputs, grad):
        """Re-run the trainable layers last to first, threading the gradient through."""
        for j in range(len(inputs) - 1, -1, -1):
            x = inputs[j].detach().requires_grad_(True)
            out = adapter.call(self.detach_at + 1 + j, x, pos_ids)
            out.backward(grad)
            grad = x.grad
            self.cache.evict_all()
