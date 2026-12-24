"""Running decoder layers one at a time: rotary, adapters and output scaling."""
import warnings

import torch


def _rebuild_inv_freq(rotary_mod, cfg, layer_type: str | None = None) -> torch.Tensor:
    """Recompute a RoPE module inv_freq buffer from the model config.

    The model is materialised on the meta device, so every buffer - including
    inv_freq - starts out without real storage. We rebuild it with the same
    routine transformers itself uses (ROPE_INIT_FUNCTIONS), driven by the
    config, so the rotary dimension, theta and any rope_scaling are honoured
    instead of being guessed.

    ``layer_type`` exists for stacks that carry one RoPE per layer type. Those
    register the buffer under a name built from the type ("default_inv_freq",
    "hybrid_sliding_inv_freq") and look it up by that name in forward, so the
    buffer has to be rebuilt per type from that type's own parameters. Calling
    this with no layer_type covers the ordinary single-RoPE case and is what
    every other model needs.
    """
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
    # rope_type lives in config.rope_parameters on transformers 5.x and in
    # config.rope_scaling (or top-level rope_theta) on 4.x. The "default"
    # type has no entry in ROPE_INIT_FUNCTIONS - it is computed by the rotary
    # class itself, so we dispatch to that static method when present.
    all_rp = getattr(cfg, "rope_parameters", None) or getattr(cfg, "rope_scaling", None) or {}
    if layer_type is None:
        rp = all_rp
        default_fn = getattr(type(rotary_mod), "compute_default_rope_parameters", None)
    else:
        sub = all_rp.get(layer_type)
        if sub is None:
            raise ValueError(
                f"layer type {layer_type!r} has no rope parameters; config has "
                f"{sorted(all_rp)}"
            )
        rp = sub
        fn = ROPE_INIT_FUNCTIONS.get(rp.get("rope_type", rp.get("type", "default")))
        if fn is not None:
            default_fn = fn
        else:
            cls_fn = getattr(type(rotary_mod), "compute_default_rope_parameters", None)
            default_fn = cls_fn if callable(cls_fn) else None
    rope_type = rp.get("rope_type", rp.get("type", "default"))
    if rope_type == "default" and callable(default_fn):
        # transformers 5.17 deprecates the device kwarg (removed in 5.18).
        # Inspect the signature so we neither emit a FutureWarning on 5.17
        # nor crash with a TypeError on 5.18+.
        import inspect as _inspect
        _params = _inspect.signature(default_fn).parameters
        kwargs = {}
        if layer_type is not None and "layer_type" in _params:
            kwargs["layer_type"] = layer_type
        if "device" in _params:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                inv_freq, attn_scaling = default_fn(cfg, **kwargs, device=torch.device("cpu"))
        else:
            inv_freq, attn_scaling = default_fn(cfg, **kwargs)
    else:
        if rope_type not in ROPE_INIT_FUNCTIONS:
            raise ValueError(f"unsupported rope_type {rope_type!r}")
        kwargs = {}
        _fn = ROPE_INIT_FUNCTIONS[rope_type]
        import inspect as _inspect
        if layer_type is not None and "layer_type" in _inspect.signature(_fn).parameters:
            kwargs["layer_type"] = layer_type
        inv_freq, attn_scaling = _fn(
            cfg, **kwargs, device=torch.device("cpu"), seq_len=None
        )
    head_dim = getattr(cfg, "head_dim", None) or (
        cfg.hidden_size // cfg.num_attention_heads
    )
    # partial_rotary_factor shrinks the rotary dim below head_dim (Phi-3 etc).
    prf = getattr(cfg, "partial_rotary_factor", 1.0) or 1.0
    rot_dim = int(head_dim * prf)
    # Some rope init helpers return a bare tensor rather than a
    # (inv_freq, scaling) tuple depending on version; normalise both.
    if isinstance(inv_freq, (tuple, list)):
        inv_freq, attn_scaling = inv_freq[0], inv_freq[1]
    if attn_scaling and attn_scaling != 1.0 and hasattr(rotary_mod, "attention_scaling"):
        rotary_mod.attention_scaling = attn_scaling
    expected = rot_dim // 2
    if inv_freq.shape[0] != expected:
        raise ValueError(
            f"rebuilt RoPE inv_freq has {inv_freq.shape[0]} entries but "
            f"rotary dim {rot_dim} (head_dim={head_dim}, "
            f"partial_rotary_factor={prf}) requires {expected}"
        )
    return inv_freq


class _DecoderAdapter:
    """Runs a decoder stack that does not match USAF's assumptions.

    USAF assumed every decoder layer takes a 4-D causal mask tensor, returns a
    bare hidden state, and shares one set of rotary embeddings with the whole
    stack. A stack that differs on any of those three is signalled by
    transformers with ``config.layer_types`` - a per-layer type list that exists
    precisely to say the layers are not alike. ZAYA uses it for full versus
    sliding attention, and there the rotary looks its frequencies up by layer
    type, attention wants a dict of named masks, and the layer returns
    (hidden, router_hidden) as a pair.

    Without this, a run gets all the way through downloading, detecting and
    quantizing the model and then dies in the first forward. Nothing up to that
    point says the architecture is unsupported, which is what makes it look like
    a crash rather than a gap.

    The adaptations are driven by config.layer_types rather than by a model name,
    so they apply to any stack transformers marks as heterogeneous.
    """

    def __init__(self, layers, rotary, cfg, hidden, pos_ids, mask):
        self.layers = layers
        self.hybrid = bool(getattr(cfg, "layer_types", None))
        self.layer_types = list(getattr(cfg, "layer_types", []) or [])
        if self.hybrid:
            self.pe = {}
            for lt in dict.fromkeys(self.layer_types):
                self.pe[lt] = rotary(hidden, position_ids=pos_ids, layer_type=lt)
            self.mask = {"causal": mask, "padding": None}
        else:
            self.pe = rotary(hidden, position_ids=pos_ids)
            self.mask = mask

    def layer_type(self, i: int) -> str | None:
        if not self.hybrid or i >= len(self.layer_types):
            return None
        return self.layer_types[i]

    def call(self, i: int, h, pos_ids):
        """Run layer i, picking the right mask and rotary and unwrapping output."""
        lt = self.layer_type(i)
        pe = self.pe.get(lt) if self.hybrid else self.pe
        out = self.layers[i](h, attention_mask=self.mask, position_ids=pos_ids,
                            position_embeddings=pe)
        # Routers that hand a running summary to the next layer return a pair.
        # The summary is only needed for auxiliary router losses, which the
        # sparse path does not use, so the hidden state is the tensor to carry.
        if isinstance(out, (tuple, list)):
            out = out[0]
        return out


def embedding_scale(cfg) -> float:
    """What the model multiplies its embedding by, before the first layer.

    GraniteMoe does this between the embedding and the first layer, not inside
    the Embedding, so a replay of the stack that calls the embedding directly
    hands every layer an input of the right shape and the wrong size. For this
    checkpoint it is 12.0, and the run that left it out reported an opening
    loss of 55.4 on a model whose real loss on the same rows is 2.46.

    A missing multiplier is 1.0, which is every stack this repository has run
    until now, and it has to be a real answer rather than an exception: the fix
    cannot be allowed to break the models it is not for.

    Zero counts as missing. A scale of zero would zero the embedding and leave
    a model that predicts one token forever, and no config means that.
    """
    mult = getattr(cfg, "embedding_multiplier", None)
    if mult is None:
        return 1.0
    try:
        v = float(mult)
    except (TypeError, ValueError):
        return 1.0
    return v if v > 0.0 else 1.0


def scaled_embedding(embed, cfg):
    """embed(input_ids) as the model computes it, multiplier included.

    This is what the training replay calls instead of the embedding directly.
    It is a named function so the wiring can be checked: a test that only
    exercises embedding_scale passes with the call site reverted, which is how
    a fix for this exact bug sat in a branch and changed nothing.
    """
    mult = embedding_scale(cfg)
    if mult == 1.0:
        return embed

    def _scaled(input_ids):
        return embed(input_ids) * mult

    return _scaled


def cache_source_key(model_path: str, cfg) -> str:
    """What the frozen cache is keyed on, beside the samples and the layer.

    The activations in that file are the output of the model's own forward up to
    DETACH_AT, so anything that changes what the model does to an input belongs
    in the key. The embedding multiplier is such a thing: a cache built without
    it holds hidden states twelve times too small, and a run that reuses it is
    training on activations no forward of this model ever produces. The
    fingerprint decided whether a cache on disk was accepted, and it only ever
    hashed a path - a path does not change when the arithmetic does.
    """
    return f"{model_path}|mult={embedding_scale(cfg)}"


def logits_scaling(cfg) -> float:
    """What the model divides its logits by, after the output head.

    GraniteMoe divides them by config.logits_scaling and the training loss did
    not. Together with the embedding multiplier - which is the same kind of
    omission, a scalar the model applies outside the module that owns it - the
    two of them are the whole difference between a replay that measures the
    model and one that measures a different function: 55.4 against 2.46 on the
    same rows.

    A missing value is 1.0, so a stack that does not scale its logits is not
    divided by anything.
    """
    v = getattr(cfg, "logits_scaling", None)
    if v is None:
        return 1.0
    try:
        f = float(v)
    except (TypeError, ValueError):
        return 1.0
    return f if f != 0.0 else 1.0


def scaled_logits(lm_head, cfg, hidden, norm_fn):
    """The logits the way the model computes them.

    The final norm, the head, and the scale, in that order. Named so the wiring
    can be tested - a test that only exercises logits_scaling passes with the
    call site reverted, which is the same trap the embedding fix walked into.
    """
    h = norm_fn(hidden) if norm_fn is not None else hidden
    out = lm_head(h)
    f = logits_scaling(cfg)
    return out if f == 1.0 else out / f
