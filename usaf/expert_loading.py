"""Finding the expert modules and loading everything else onto the model."""
from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from usaf.layer_replay import _rebuild_inv_freq
from usaf.model_factory import _loaded_router_name
from usaf.place import _clear, _place
from usaf.train_data import _validate_quant_weights
from usaf.utils import resolve_dtype

if TYPE_CHECKING:
    from usaf.train import TrainConfig


def _weights_to_load(wf: dict, mp, expert_tensor_names: set[str]) -> dict:
    """Which file keys to load, and under which module name.

    Returns disk name -> module name for everything that is not an expert
    weight and exists on the model.

    The exclusion is by exact name, and the shape of this function is the reason.
    It used to be "is this name under one of the expert modules", which is right
    when the experts are a module of their own and wrong when they are not: a
    release that inlines them into block_sparse_moe puts the router in the same
    place. The router was then skipped along with the experts, never loaded, left
    on the meta device it had been built with, and the first backward died on it -
    after a line reporting 146 of 170 parameters loaded, which is 24 short, which
    is one router per layer, which nothing said out loud.

    Both the count and what the models actually are are decided here, so a test
    can ask this function rather than re-deciding what it does.
    """
    out = {}
    for disk_name in wf:
        name = _resolve_module_name(disk_name, mp)
        if name in expert_tensor_names:
            continue
        if name not in mp:
            continue
        out[disk_name] = name
    return out


def _install_expert_hooks(model, expert_modules: set[str], cache) -> int:
    """Put the fill-and-empty hooks on the expert modules, and return how many.

    This is its own function because installing the hooks and finding the expert
    modules are the same question asked twice, and asking it two different ways is
    exactly the bug: the importance capture unwrapped the model and found all 24,
    while the installation enumerated the wrapper, matched nothing, and installed
    nothing. The expert parameters were then cleared and never refilled, the hooks
    meant to refill them did not exist, and the first backward died on a tensor
    still sitting on the meta device it had been built with.

    Nothing about that is visible until the backward, and the loss curve before it
    looks like a run that is working.

    The count is returned so a caller can say so, and so a test can check the
    installation rather than the lookup that feeds it - a test on the lookup alone
    passes with the installation broken, which is the other half of the same trap.

    The names are written with _place rather than assigned onto the container,
    because on a release that keeps the experts inside submodules the forward reads
    the submodule and not the container, and the assignment is silently a no-op.
    """
    found = _expert_modules_by_name(model, expert_modules)
    for mname, mod in found.items():
        def make_pre(name):
            def pre(module, args):
                for pn, param in cache.get_expert_weights(name).items():
                    _place(module, pn, param)
            return pre

        def make_post(name):
            def post(module, args, output):
                for pn in cache.get_expert_weights(name):
                    _clear(module, [pn])
                return output
            return post

        _clear(mod, cache.get_expert_weights(mname))

        mod.register_forward_pre_hook(make_pre(mname))
        mod.register_forward_hook(make_post(mname))

    return len(found)


def _expert_modules_by_name(model, expert_modules):
    """Map expert module name to module, looking through a DataParallel wrapper.

    nn.DataParallel keeps the model as .module and prefixes every name it
    reports with "module.". Enumerating the wrapper therefore finds none of the
    expert modules, and the sparse-gradient hooks that are installed by name
    silently never get installed: the run trains nothing, the loss sits near
    ln(vocab), and the run still reports Complete. The wrapper shares the module
    objects, so unwrapping changes which names are looked up and nothing else -
    the attributes land on the same modules the forward pass uses.

    The unwrapping is by attribute rather than by isinstance, because the
    wrapper under CUDA is not the class imported on this machine, and a check
    against the wrong class is a check that never fires. The chain is followed
    only while it finds nothing, so a model that needs no unwrapping is left alone.

    The count is checked because the failure mode is silence, and the error names
    what it did find as well as what it wanted: a list of what is missing on its
    own is a guess, and the guess was wrong three times before this line.
    """
    root = model
    found = {n: m for n, m in root.named_modules() if n in expert_modules}
    depth = 0
    while not found and hasattr(root, "module"):
        root = root.module
        depth += 1
        if depth > 8:
            break
        found = {n: m for n, m in root.named_modules() if n in expert_modules}
    if len(found) != len(expert_modules):
        missing = sorted(expert_modules - set(found))
        seen = [n for n, _ in root.named_modules() if "expert" in n][:6]
        raise SystemExit(
            f"no expert modules found: {len(found)} of {len(expert_modules)}"
            f" matched under {type(model).__name__}, unwrapped {depth} time(s)"
            f" to {type(root).__name__}."
            f"\n  expected: {missing[:3]}"
            f"\n  expert-like names actually present: {seen}"
        )
    return found


def _expert_shapes(model, expert_modules: set[str]) -> dict[str, tuple]:
    """The expert tensors the model actually has, before anything clears them.

    Called before the cache hooks wipe ``_parameters``: after that the module
    carries whatever the q4 file said it should, which is exactly the thing
    that needs checking.
    """
    out: dict[str, tuple] = {}
    for mname, mod in model.named_modules():
        if mname in expert_modules:
            for pn, p in mod._parameters.items():
                out[f"{mname}.{pn}"] = tuple(p.shape)
    return out


def _expert_module_names(moe_cfg) -> set[str]:
    """Return the set of expert module names for this architecture.

    Derived from the *detected* expert_prefix (e.g. "model.layers.{i}.mlp.experts")
    instead of hardcoding a ".mlp.experts" suffix. The previous suffix check
    never matched architectures whose experts live under a different path,
    silently leaving the forward hooks uninstalled.
    """
    return {moe_cfg.expert_prefix.format(i=i) for i in getattr(moe_cfg, 'moe_layers', range(moe_cfg.num_layers))}


def _resolve_module_name(disk_name: str, mp: dict) -> str:
    """The name this tensor has on the model, given the name in the file.

    The router keeps its layer component in some transformers releases and loses
    it in others, so the same tensor has two spellings and which one the module
    uses is a property of the release, not of the file. Asking the model is the
    only thing that answers it: collapsing unconditionally fixes the flattened
    release and breaks the one that kept it, and the failure is every router left
    on the meta device, reported under a name that is in the checkpoint already.

    The exact name is tried first, so a model that does have it is never
    rewritten. A name the model has neither way comes back collapsed, which the
    caller rejects on the membership test - resolving must not invent a third
    spelling that no loader would find.
    """
    if disk_name in mp:
        return disk_name
    # Mixtral files keep the router under block_sparse_moe, the module is mlp
    renamed = disk_name.replace(".block_sparse_moe.", ".mlp.")
    if renamed in mp:
        return renamed
    return _loaded_router_name(disk_name)


def _layer_is_trainable(param_name: str, train_layers: set[int]) -> bool:
    """Return True if param_name belongs to one of the trainable layers.

    Parses "model.layers.<i>...." and compares <i> against the trainable set.
    """
    parts = param_name.split(".")
    if "layers" not in parts:
        return False
    try:
        idx = int(parts[parts.index("layers") + 1])
    except (IndexError, ValueError):
        return False
    return idx in train_layers


def materialize_meta_tensors(model, cfg, device, model_path, expert_modules):
    '''Fill in every tensor a meta-device model was built with.

    A model built under torch.device('meta') has no storage anywhere, and USAF
    clears the expert parameters on purpose: they are refilled from the quantized
    cache by forward pre-hooks. Everything else has to be filled here, because
    the first forward to reach a meta tensor does arithmetic against a real one
    and dies with 'Tensor on device meta is not on the expected device', which
    names neither the tensor nor the module.

    Three kinds of tensor, three treatments, in this order:

    RoPE frequency buffers are rebuilt from the config, by the same code the
    model itself uses, including the per-layer-type naming a heterogeneous stack
    registers. The clone of the frequencies that sits next to them, under the
    same name with an _original_ suffix, is a copy and is filled from the primary
    it was cloned from.

    A tied output head is re-tied to the input embedding, because a tied config
    stores the weights once and a reader that goes by name finds nothing for the
    head.

    Buffers that are registered but not persisted are zero-filled and named: an
    aux-loss accumulator has no checkpoint entry and no reconstruction rule, and
    zeros are its true value before the first step. A PARAMETER in that position
    is not filled, because a zeroed weight trains and exports as a model that
    looks fine and is wrong; those stop the run with their names attached.

    Expert tensors are excluded throughout: finding them on meta is the design.
    '''
    for mn, mod in model.named_modules():
        for bn, b in list(mod._buffers.items()):
            if b is not None and b.device.type == "meta":
                # RoPE buffers may be named per layer type (<type>_inv_freq). Their "original"
                # clones are skipped here and filled from the primary below.
                if bn == "inv_freq":
                    _lt = None
                elif bn == "original_inv_freq" or bn.endswith("_original_inv_freq"):
                    _lt = None
                    bn = None
                elif bn.endswith("_inv_freq"):
                    _lt = bn[: -len("_inv_freq")]
                else:
                    _lt = None
                    bn = None
                if bn is not None:
                    # Rebuild RoPE from the config, as transformers does: rotary modules expose no dim.
                    _inv = _rebuild_inv_freq(mod, cfg, _lt).to(device=device)
                    mod._buffers[bn] = _inv

    # transformers keeps a clone of the frequencies next to the primary one,
    # with or without a layer-type prefix, and dynamic/linear rope reads it. It
    # is a copy, so it is filled from the primary rather than rebuilt. This runs
    # over every module rather than inside the loop above, because the bare
    # name is exactly the case where no primary was rebuilt to nest it in.
    # Stripping the suffix off the bare name leaves nothing, so its primary is
    # simply inv_freq; a per-type name keeps its type in front.
    for _mn2, _mod2 in model.named_modules():
        for _bn2, _b2 in list(_mod2._buffers.items()):
            if _bn2 != "original_inv_freq" and not _bn2.endswith("_original_inv_freq"):
                continue
            if _b2 is None or _b2.device.type != "meta":
                continue
            _base = _bn2[: -len("_original_inv_freq")]
            _prim = (_base + "_inv_freq") if _base else "inv_freq"
            _src = _mod2._buffers.get(_prim)
            if _src is not None and _src.device.type != "meta":
                _mod2._buffers[_bn2] = _src.clone()


    # A config with tie_word_embeddings does not store lm_head.weight in the
    # checkpoint - it is the input embedding. ZAYA1-8B is tied, so lm_head came
    # out of the load on meta and the first forward died in the head. Re-tie it
    # from the embedding that was just loaded, which is what the tied config
    # means, rather than inventing a second copy of the weights.
    if getattr(cfg, "tie_word_embeddings", False):
        _emb = dict(model.named_parameters()).get("model.embed_tokens.weight")
        _head = None
        for _mn3, _mod3 in model.named_modules():
            if _mn3.endswith("lm_head"):
                _head = _mod3
                break
        if _emb is not None and _head is not None and \
                _head.weight.device.type == "meta":
            _head.weight = nn.Parameter(
                _emb.detach().clone().to(device=device), requires_grad=False)
            print("  tied lm_head.weight to the input embedding", flush=True)

    # Non-persisted buffers (e.g. router bias accumulators) have no checkpoint entry:
    # zero them. Never zero-fill a parameter, that would export a broken model.
    zeroed: list[str] = []
    for _mn4, _mod4 in model.named_modules():
        for _bn4, _b4 in list(_mod4._buffers.items()):
            if _b4 is None or _b4.device.type != "meta":
                continue
            _mod4._buffers[_bn4] = torch.zeros(
                _b4.shape, dtype=_b4.dtype, device=device)
            zeroed.append(_mn4 + "." + _bn4)
    if zeroed:
        uniq_z = sorted(set(zeroed))
        print(f"  {len(uniq_z)} non-persistent buffer(s) zero-filled "
              f"(not stored in the checkpoint): "
              + ", ".join(uniq_z[:3])
              + (f", ... and {len(uniq_z) - 3} more" if len(uniq_z) > 3 else ""),
              flush=True)

    # Fail now, by name, on anything still on meta. Experts are excluded: the forward
    # pre-hooks refill them from the quantized cache.
    def _is_expert(_name):
        return any(_name == _em or _name.startswith(_em + ".") for _em in expert_modules)

    still_meta = [
        n for n, p in model.named_parameters()
        if p is not None and p.device.type == "meta" and not _is_expert(n)
    ]
    for _n, _m in model.named_modules():
        for _bn, _b in list(_m._buffers.items()):
            if _b is not None and _b.device.type == "meta" and not _is_expert(_n):
                still_meta.append(_n + "." + _bn)
        for _pn, _p in list(_m._parameters.items()):
            if _p is not None and _p.device.type == "meta" and not _is_expert(_n):
                still_meta.append(_n + "." + _pn)
    if still_meta:
        uniq = sorted(set(still_meta))
        raise SystemExit(
            f"{len(uniq)} tensors are still on the meta device after loading, so the"
            " first forward will fail:\n  " + "\n  ".join(uniq[:12])
            + (f"\n  ... and {len(uniq) - 12} more" if len(uniq) > 12 else "")
            + f"\n\nThey are not in {model_path} and are not expert weights,"
            " so nothing in the load path can fill them. This architecture has"
            " tensors USAF does not materialise."
        )


def _load_model(config: TrainConfig, moe_cfg, device: torch.device,
                train_layers: set[int]):
    """Load model with quantized expert streaming."""
    from safetensors import safe_open
    from transformers import AutoConfig

    with torch.device("meta"):
        cfg = AutoConfig.from_pretrained(config.model_path, trust_remote_code=True)
        from transformers import AutoModelForCausalLM
        try:
            model = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True)
        except Exception as e:
            # The bare except used to substitute a Qwen3-MoE for whatever failed
            # to build, which turns "this transformers cannot load that model"
            # into "train a different model" - quietly, and with a loss curve
            # that looks like progress. The substitution is only meaningful when
            # the config really is a Qwen3-MoE, and then it is a name-resolution
            # convenience rather than a rescue. Anything else stops.
            mt = str(getattr(cfg, "model_type", "") or "").lower()
            if "qwen3_moe" not in mt:
                raise SystemExit(
                    f"transformers {__import__('transformers').__version__} "
                    f"cannot build "
                    f"{getattr(cfg, 'model_type', type(cfg).__name__)} from "
                    f"{config.model_path}, and it is not a Qwen3-MoE so there is "
                    f"nothing to fall back to: {type(e).__name__}: {e}"
                ) from e
            from transformers.models.qwen3_moe import Qwen3MoeForCausalLM
            model = Qwen3MoeForCausalLM(cfg)

    # The checkpoint says which key a tensor was saved under; the model says
    # which module holds it, and those are not the same question. Resolving the
    # prefix here is what keeps a release that inlines the experts from being
    # read as one that has no expert modules at all.
    from usaf.model_factory import resolve_expert_layout

    before_prefix = moe_cfg.expert_prefix
    moe_cfg = resolve_expert_layout(model, moe_cfg)
    if moe_cfg.expert_prefix != before_prefix:
        print(f"Expert prefix: {before_prefix} -> {moe_cfg.expert_prefix} "
              f"(this release keeps them there)")
    else:
        print(f"Expert prefix: {moe_cfg.expert_prefix} confirmed on the model")

    # The names too, because the prefix alone is half the answer and the half that
    # prints is the half that was already right. A run that resolves the prefix,
    # finds the modules, and then writes the weights somewhere the forward does
    # not look looks identical from here to a run that is working, and the two
    # differ only in a line that was not printed. What it will use, it says.
    print(f"Expert tensors: {moe_cfg.expert_param_names}")

    # Router bookkeeping: suffix (from the detected config) and the dict of
    # trainable gate params, returned so _run_training can optimize them.

    router_suffix = moe_cfg.router_path
    router_params: dict[str, nn.Parameter] = {}

    import glob as _glob
    if os.path.isdir(config.model_path):
        st_path = config.model_path
    else:
        from transformers.utils import cached_file
        st_path = str(Path(cached_file(config.model_path, "config.json")).parent)

    st_files = sorted(_glob.glob(os.path.join(st_path, "*.safetensors")))
    wf = {}
    for fn in st_files:
        with safe_open(fn, framework="pt") as sf:
            for key in sf.keys():
                wf[key] = os.path.basename(fn)

    _expert_modules = _expert_module_names(moe_cfg)
    # The expert TENSORS, as names. The skip used to be "is this name under one
    # of the expert modules", which is right when the experts are a module of
    # their own and wrong when they are not: a release that inlines them into
    # block_sparse_moe puts the router in the same place, so the router was
    # skipped along with the experts, stayed on the meta device, and the backward
    # died on it. The expert tensors are named exactly; nothing else under the
    # module is one.
    _expert_tensor_names = {
        f"{moe_cfg.expert_prefix.format(i=li)}.{pn}"
        for li in moe_cfg.moe_layers
        for pn in moe_cfg.expert_param_names
    }
    mp = dict(model.named_parameters())
    n_loaded = 0
    # Every non-expert weight used to be cast with .half(), whatever the model
    # was written in. A bf16 checkpoint - ZAYA1 declares dtype bfloat16 and
    # keeps its residual stream in fp32 by design - came back as fp16, and the
    # mismatch is what made it unusable. The run dtype is chosen once, up
    # front, and applies to the weights, the causal mask and the rotary path.
    run_dtype = resolve_dtype(getattr(config, "dtype", "auto"), device)
    # The 4-bit format is fp16 by construction: dequantize_4bit, the expert
    # cache and the mmapped readers all hand back float16, and the scales are
    # stored as fp16. Loading the dense weights in a different precision only
    # produces "expected m1 and m2 to have the same dtype". So a quantized run
    # is fp16, and asking for anything else is an error rather than a silent
    # half-applied setting. Unquantized runs are free to use bf16, which is
    # what a bf16-native model on a T4 should run as.
    if run_dtype != torch.float16:
        raise SystemExit(
            f"--dtype {getattr(config, 'dtype', 'auto')!r} is not supported yet: the "
            "expert path is float16 by construction. dequantize_4bit, the mmapped "
            "readers and the expert cache all return float16, and dense weights in "
            "another precision fail at the first expert matmul with a dtype "
            "mismatch. The 4-bit scales are stored as fp16 too.\n"
            "  Use --dtype fp16 (or auto). Making the expert path precision-parametric "
            "is what would unlock bf16, and it is a real change, not a flag."
        )
    _to_load = _weights_to_load(wf, mp, _expert_tensor_names)
    for disk_name in sorted(_to_load):
        name = _to_load[disk_name]
        with safe_open(os.path.join(st_path, wf[disk_name]), framework="pt") as sf:
            tensor = sf.get_tensor(disk_name).to(run_dtype)
        parts = name.split(".")
        obj = model
        for p in parts[:-1]:
            obj = getattr(obj, p)
        # The router (gate) of each trainable layer is trained alongside the
        # sparse experts. For MoE models the gate decides which experts fire
        # and is the single highest-leverage parameter to update - LoRA-style
        # adapter methods cannot touch it. Mark it requires_grad and collect
        # it for a separate optimizer (see _run_training).
        train_gate = (name.endswith(router_suffix) and _layer_is_trainable(name, train_layers))
        obj._parameters[parts[-1]] = nn.Parameter(
            tensor.to(device=device), requires_grad=train_gate)
        if train_gate:
            router_params[name] = obj._parameters[parts[-1]]
        n_loaded += 1

    print(f"  {n_loaded} non-expert params loaded")
    materialize_meta_tensors(model, cfg, device, config.model_path, _expert_modules)


    q_dict = torch.load(config.quant_path, map_location="cpu", weights_only=True)
    _validate_quant_weights(q_dict, _expert_shapes(model, _expert_modules), config.quant_path)
    from usaf.moe_loader import QuantizedExpertCache
    cache = QuantizedExpertCache(q_dict, device, max_cached=1, group_size=128,
                                expert_prefix=moe_cfg.expert_prefix)

    # from_config leaves the model in training mode, and the trainer replays layers by
    # hand: with dropout on, the frozen cache, the backward and the evaluation all
    # see a different model. Gradients do not depend on the mode.
    model.eval()

    _n_hooked = _install_expert_hooks(model, _expert_modules, cache)
    print(f'Expert modules: {_n_hooked} of {len(_expert_modules)} hooked,'
          f'over {moe_cfg.num_layers} layers')

    return model, cache, q_dict, wf, st_path, router_params, cfg
