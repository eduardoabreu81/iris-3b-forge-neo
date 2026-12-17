# Iris 3B support for Forge Neo
# The few runtime pieces the DiT calls: Forge Neo's, ComfyUI's on reForge, or plain torch outside both (CPU tests).

import contextlib

import torch

try:
    from backend import attention as _forge_attention
    from backend.memory_management import cast_to as _forge_cast_to
    from backend.operations import main_stream_worker, weights_manual_cast
except ImportError:
    _forge_attention = None
    _forge_cast_to = None
    main_stream_worker = None
    weights_manual_cast = None

_comfy_attention = None
if _forge_attention is None:
    try:
        from comfy.ldm.modules import attention as _comfy_attention
    except ImportError:  # outside both Forges: eager backend on CPU
        pass

__all__ = ["attention", "cast_to", "rms_norm", "weight_and_bias"]


def cast_to(weight, dtype=None, device=None):
    if _forge_cast_to is not None:
        return _forge_cast_to(weight, dtype=dtype, device=device)
    return weight.to(dtype=dtype, device=device)


def attention(q, k, v, mask=None, transformer_options=None):
    """q: [B, Hq, S, D]; k, v: [B, Hkv, S, D] (GQA) -> [B, S, Hq * D].

    transformer_options reach Forge's attention wrapper, which applies attention overrides such as the Sparse
    Attention Integrated extension. Forge's backends only handle GQA when told (and its flash/sage fallbacks not
    at all), so the key/value heads are expanded here: query head i reads kv head i // (Hq / Hkv), as SDPA's
    enable_gqa does. The torch fallback (CPU tests) pins the MATH backend, the plain reference implementation.
    """
    if (_forge_attention is not None or _comfy_attention is not None) and k.shape[1] != q.shape[1]:
        groups = q.shape[1] // k.shape[1]
        k, v = k.repeat_interleave(groups, dim=1), v.repeat_interleave(groups, dim=1)
    if _forge_attention is not None:
        # looked up per call: Forge picks its attention function at import time and other extensions may wrap it
        return _forge_attention.attention_function(q, k, v, q.shape[1], mask=mask, skip_reshape=True,
                                                   transformer_options=transformer_options or {})
    if _comfy_attention is not None:
        return _comfy_attention.optimized_attention(q, k, v, q.shape[1], mask=mask, skip_reshape=True,
                                                    transformer_options=transformer_options or {})
    from torch.nn.attention import SDPBackend, sdpa_kernel

    with sdpa_kernel(SDPBackend.MATH):
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                                               enable_gqa=q.shape[1] != k.shape[1])
    return out.transpose(1, 2).reshape(q.shape[0], q.shape[2], -1)


@contextlib.contextmanager
def weight_and_bias(layer, ref):
    """A layer's weight and bias on ref's device and dtype, LoRA patches applied, as both Forges' own layers do."""
    if weights_manual_cast is not None and hasattr(layer, "weight_function"):
        weight, bias, signal = weights_manual_cast(layer, ref)
        with main_stream_worker(weight, bias, signal):
            yield weight, bias
        return
    if hasattr(layer, "cast_weight"):  # a ComfyUI layer
        with layer.cast_weight(ref) as (weight, bias):
            yield weight, bias
        return
    yield layer.weight.to(ref), (layer.bias.to(ref) if getattr(layer, "bias", None) is not None else None)


def rms_norm(layer, x):
    """layer (an RMSNorm) applied in x's own dtype, whatever the layer's storage, LoRA patches applied."""
    with weight_and_bias(layer, x) as (weight, _):
        return torch.nn.functional.rms_norm(x, layer.normalized_shape, weight, layer.eps)
