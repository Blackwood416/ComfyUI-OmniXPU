"""A770: make asym_w4a8_int8 usable as a text encoder without a bf16 blow-up.

``qwen3.5_9b_w4a8_gptq`` could not run on an Arc A770. Four independent gates
each forced a full dequantize, and the bf16 form of the encoder is 12.35 GiB --
more than the card has, so every attempt ended in ``UR_RESULT_ERROR_OUT_OF_RESOURCES``
or an access violation. This adapter opens all four, and nothing else:

1. ``comfy.ops.forward_comfy_cast_weights`` dequantized whenever
   ``self._full_precision_mm`` was set. ComfyUI sets that flag for every format in
   ``get_disabled_quant_formats()``, which lists ``asym_w4a8_int8`` only because
   ``supports_int8_compute()`` is hardcoded False for Intel XPU. The XPU backend
   does provide ``w4a8_int8_linear``, so the inference is wrong here. Only a
   checkpoint-declared ``full_precision_matrix_mult`` still counts.

2. ``comfy.ops.cast_bias_weight`` -> ``post_cast`` -> ``to_dequant`` dequantizes
   whenever the storage dtype differs from the compute dtype -- always true for a
   QuantizedTensor. The weight is handed back packed instead.

3. ``comfy_kitchen.tensor.w4a8_int8`` dispatches through the registry, and the XPU
   backend declares ``"x": ParamConstraint({fp16, bf16})``. The text encoder feeds
   float32 (its norm output), so dispatch silently picked the eager backend and
   dequantized. Activations are aligned to bf16 at that boundary.

4. With 1-3 open the call reaches the native kernel; weights stay quantized and
   residency drops from 12.35 GiB to the packed 6.84 GiB.

A770/DG2 only. Every step is reversible: ``OMNIXPU_W4A8_ENCODER=0`` restores
stock behaviour. A checkpoint that asks for full precision is still honoured.
"""

from __future__ import annotations

import dataclasses
import logging

import torch

from ..patches.debug import log_debug_event

log = logging.getLogger("ComfyUI-OmniXPU")

_MARKER = "__omnixpu_w4a8_encoder__"
_CAST_MARKER = "__omnixpu_w4a8_cast__"
_LAYOUT_MARKER = "__omnixpu_w4a8_layout__"

_QuantizedTensor = None
_AsymLayout = None
_comfy_ops = None
_original_cast = None
_original_declared = None

_deferred = set()


def _native_w4a8_available(module) -> bool:
    """True when the XPU backend can run this module's format natively."""
    try:
        from comfy_kitchen.registry import registry
        fmt = getattr(module, "quant_format", None)
        if fmt == "asym_w4a8_int8":
            return registry.get_capable_backend("w4a8_int8_linear") == "xpu"
        if fmt == "int8_tensorwise":
            return registry.get_capable_backend("int8_linear") == "xpu"
    except Exception:
        pass
    return False


def _declared_full_precision(module) -> bool:
    """Honour full_precision_matrix_mult; ignore the inferred XPU fallback."""
    if getattr(module, "_full_precision_mm_config", None):
        return True
    if not getattr(module, "_full_precision_mm", False):
        return False
    return not _native_w4a8_available(module)


# --- step 1: stop ops.py from dequantizing the weight -----------------------

def _clear_inferred_full_precision(module) -> bool:
    """Drop the inferred _full_precision_mm on a module we can run natively.

    No patch to comfy/ops.py is needed: cast_bias_weight runs before the
    ``if self._full_precision_mm`` guard, so clearing the instance attribute here
    is enough, and it is per-module rather than global. A checkpoint-declared
    full_precision_matrix_mult is never touched.
    """
    if getattr(module, "_full_precision_mm_config", None):
        return False
    if not getattr(module, "_full_precision_mm", False):
        return False
    module._full_precision_mm = False
    return True


# --- step 2: keep the weight packed through cast_bias_weight -----------------

def _defer_reason(s):
    if len(getattr(s, "weight_function", ()) or ()):
        return "weight_function"
    if len(getattr(s, "bias_function", ()) or ()):
        return "bias_function"
    weight = getattr(s, "weight", None)
    if not isinstance(weight, _QuantizedTensor):
        return "not_quantized"
    layout = getattr(weight, "_layout_cls", None)
    name = layout if isinstance(layout, str) else getattr(layout, "__name__", None)
    if name != "AsymW4A8Int8Layout":
        return "not_w4a8"
    params = getattr(weight, "_params", None)
    if params is None:
        return "no_params"
    if getattr(params, "correction", None) is not None:
        return "has_correction"
    prefetch = getattr(s, "_prefetch", None)
    if isinstance(prefetch, dict) and prefetch.get("signature") is not None:
        return "vbar_prefetch"
    return None


def _patched_cast_bias_weight(s, input=None, dtype=None, device=None,
                              bias_dtype=None, offloadable=False,
                              compute_dtype=None, want_requant=False):
    reason = _defer_reason(s)
    if reason is not None:
        if reason not in ("not_quantized", "not_w4a8") and reason not in _deferred:
            if len(_deferred) < 8:
                _deferred.add(reason)
                log.info("[OmniXPU] W4A8 cast deferred: %s", reason)
        return _original_cast(
            s, input=input, dtype=dtype, device=device, bias_dtype=bias_dtype,
            offloadable=offloadable, compute_dtype=compute_dtype,
            want_requant=want_requant,
        )

    _clear_inferred_full_precision(s)

    weight = s.weight
    target = device or (input.device if input is not None
                        else weight._params.scale.device)

    qdata, s_rel, s_channel, correction, codebook = _AsymLayout.get_plain_tensors(weight)
    params = dataclasses.replace(
        weight._params,
        scale=s_rel.to(device=target, non_blocking=True),
        s_channel=(s_channel.to(device=target, non_blocking=True)
                   if s_channel is not None else None),
        codebook=(codebook.to(device=target, non_blocking=True)
                  if codebook is not None else None),
        correction=correction,
    )
    qt = _QuantizedTensor(
        qdata.to(device=target, non_blocking=True).contiguous(),
        weight._layout_cls,
        params,
    )

    chosen = dtype if dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
    bias = None
    if s.bias is not None:
        bias = s.bias.to(
            device=target,
            dtype=bias_dtype if bias_dtype is not None else chosen,
            non_blocking=True,
        )

    log_debug_event(
        "dispatch", "w4a8_keep_packed",
        {"input": input, "weight": qdata, "bias": bias},
        details={"hit": True, "compute_dtype": str(chosen)},
        verbose_only=True,
    )
    return qt, bias, (None, None, None)


def _install_keep_packed(comfy_ops, quantized_tensor_type, layout_cls) -> bool:
    global _QuantizedTensor, _AsymLayout, _comfy_ops, _original_cast
    _QuantizedTensor = quantized_tensor_type
    _AsymLayout = layout_cls
    _comfy_ops = comfy_ops

    current = comfy_ops.cast_bias_weight
    if getattr(current, _CAST_MARKER, False):
        return True
    _original_cast = current
    setattr(_patched_cast_bias_weight, _CAST_MARKER, True)
    comfy_ops.cast_bias_weight = _patched_cast_bias_weight
    return True


# --- step 3: align the activation dtype the XPU kernel declares --------------

def _install_activation_dtype() -> bool:
    try:
        from comfy_kitchen.tensor import w4a8_int8 as layout_mod
    except ImportError:
        return False

    current = getattr(layout_mod, "_w4a8_int8_forward", None)
    if current is None or getattr(current, _LAYOUT_MARKER, False):
        return current is not None

    def _w4a8_int8_forward(input_tensor, weight, bias, out_dtype):
        # The XPU backend accepts fp16/bf16 activations only; ComfyUI feeds the
        # encoder's float32 norm output. The kernel computes in bf16 regardless,
        # and out_dtype already carries the caller's requested precision.
        if isinstance(input_tensor, torch.Tensor) and input_tensor.dtype == torch.float32:
            input_tensor = input_tensor.to(torch.bfloat16)
        return current(input_tensor, weight, bias, out_dtype)

    setattr(_w4a8_int8_forward, _LAYOUT_MARKER, True)
    layout_mod._w4a8_int8_forward = _w4a8_int8_forward
    return True


def apply():
    # Enablement is owned by config.w4a8_encoder: patches/__init__.py skips this
    # component entirely when it is off, so reaching here means it is on.
    try:
        import omni_xpu_kernel as omni_package
    except ImportError:
        return False, "omni_xpu_kernel not available"
    if getattr(omni_package, "__xpu_target__", None) != "dg2":
        return False, "A770/DG2-only route"

    try:
        import comfy.ops as comfy_ops
        from comfy.quant_ops import QuantizedTensor
        from comfy_kitchen.tensor.w4a8_int8 import AsymW4A8Int8Layout
    except ImportError as exc:
        return False, f"imports unavailable ({exc})"

    steps = []
    if _install_keep_packed(comfy_ops, QuantizedTensor, AsymW4A8Int8Layout):
        steps.append("keep_packed")
    if _install_activation_dtype():
        steps.append("act_dtype")

    if not steps:
        return False, "nothing installed"
    log.info(
        "[OmniXPU] A770: asym_w4a8_int8 encoder enabled (%s) -- weights stay "
        "packed, no bf16 materialise", ", ".join(steps),
    )
    return True, ""


def install():
    return apply()
