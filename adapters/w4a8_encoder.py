"""A770: keep asym_w4a8_int8 text encoders on the native XPU quantized path.

``comfy/sd1_clip.py`` constructs text encoder operations with
``mixed_precision_ops(..., full_precision_mm=True)``.  For ``asym_w4a8_int8``
models such as ``qwen3.5_9b_w4a8_gptq``, that forces every linear projection to
skip ComfyUI's ``weight_only_quant`` fast path and dequantize the 4-bit weight.
Even when ``weight_only_quant`` is enabled, text-encoder norms emit ``float32``
activations, while Kitchen's XPU ``w4a8_int8_linear`` constraint only accepts
``float16``/``bfloat16`` activations, causing silent fallback to the eager
backend.

This adapter fixes both gates cleanly without intercepting
``comfy.ops.cast_bias_weight`` so AIMDO DynamicVRAM / VBAR residency, meta
tensors, LoRA hooks, and ``offloadable=False`` callers remain untouched:

1. ``weight_only_quant``: inside ``mixed_precision_ops(..., full_precision_mm=True)``,
   clear the default ``_full_precision_mm`` on ``asym_w4a8_int8`` Linear layers
   after ``_load_from_state_dict`` when no checkpoint-level
   ``full_precision_matrix_mult`` or asymmetric ``correction`` is present and
   the XPU ``w4a8_int8_linear`` backend is active.  ComfyUI's native
   ``weight_only_quant=True`` path then loads and caches the packed INT8
   weights directly through VBAR without dequantization.
2. ``act_dtype``: at ``comfy_kitchen.tensor.w4a8_int8._w4a8_int8_forward``,
   cast XPU ``float32`` activations to ``bfloat16`` (preserving ``out_dtype``
   and leaving CPU / asymmetric-correction calls untouched).

A770/DG2 only.  Controlled by ``OMNIXPU_W4A8_ENCODER`` (default enabled).
"""

from __future__ import annotations

from functools import wraps
import inspect
import logging

import torch

log = logging.getLogger("ComfyUI-OmniXPU")

_MPO_MARKER = "__omnixpu_w4a8_encoder_mpo__"
_LOAD_MARKER = "__omnixpu_w4a8_encoder_load__"
_LAYOUT_MARKER = "__omnixpu_w4a8_encoder_layout__"


def _w4a8_xpu_backend_available() -> bool:
    try:
        from comfy_kitchen.registry import registry

        return registry.get_capable_backend("w4a8_int8_linear") == "xpu"
    except Exception:
        return False


def _should_clear_full_precision(module, quantized_tensor_type, backend_available) -> bool:
    if getattr(module, "quant_format", None) != "asym_w4a8_int8":
        return False
    if getattr(module, "_full_precision_mm_config", False):
        return False
    if "asym_w4a8_int8" in (getattr(module, "_disabled_formats", ()) or ()):
        return False
    weight = getattr(module, "weight", None)
    if not isinstance(weight, quantized_tensor_type):
        return False
    params = getattr(weight, "_params", None)
    if params is None or getattr(params, "correction", None) is not None:
        return False
    return bool(backend_available())


def _install_mixed_precision_ops(
    comfy_ops,
    quantized_tensor_type,
    backend_available=_w4a8_xpu_backend_available,
) -> bool:
    original = getattr(comfy_ops, "mixed_precision_ops", None)
    if original is None:
        return False
    if getattr(original, _MPO_MARKER, False):
        return True

    signature = inspect.signature(original)

    @wraps(original)
    def wrapped_mixed_precision_ops(*args, **kwargs):
        ops_cls = original(*args, **kwargs)
        try:
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            full_precision_mm = bool(bound.arguments.get("full_precision_mm", False))
        except TypeError:
            full_precision_mm = bool(kwargs.get("full_precision_mm", False))

        if not full_precision_mm:
            return ops_cls

        linear_cls = getattr(ops_cls, "Linear", None)
        orig_load = getattr(linear_cls, "_load_from_state_dict", None)
        if linear_cls is None or orig_load is None or getattr(orig_load, _LOAD_MARKER, False):
            return ops_cls

        @wraps(orig_load)
        def wrapped_load(self, *load_args, **load_kwargs):
            result = orig_load(self, *load_args, **load_kwargs)
            if _should_clear_full_precision(self, quantized_tensor_type, backend_available):
                self._full_precision_mm = False
            return result

        setattr(wrapped_load, _LOAD_MARKER, True)
        linear_cls._load_from_state_dict = wrapped_load
        return ops_cls

    setattr(wrapped_mixed_precision_ops, _MPO_MARKER, True)
    comfy_ops.mixed_precision_ops = wrapped_mixed_precision_ops
    return True


def _install_activation_dtype(
    layout_mod,
    backend_available=_w4a8_xpu_backend_available,
) -> bool:
    current = getattr(layout_mod, "_w4a8_int8_forward", None)
    if current is None:
        return False
    if getattr(current, _LAYOUT_MARKER, False):
        return True

    @wraps(current)
    def _w4a8_int8_forward(input_tensor, weight, bias, out_dtype):
        # XPU w4a8_int8_linear accepts fp16/bf16 activations while supporting
        # fp32 bias and out_dtype; align XPU fp32 text-encoder activations to
        # bf16 without affecting CPU calls or asymmetric-correction weights.
        if (
            isinstance(input_tensor, torch.Tensor)
            and input_tensor.device.type == "xpu"
            and input_tensor.dtype == torch.float32
            and getattr(getattr(weight, "_params", None), "correction", None) is None
            and backend_available()
        ):
            input_tensor = input_tensor.to(torch.bfloat16)
        return current(input_tensor, weight, bias, out_dtype)

    setattr(_w4a8_int8_forward, _LAYOUT_MARKER, True)
    layout_mod._w4a8_int8_forward = _w4a8_int8_forward
    return True


def apply():
    try:
        import omni_xpu_kernel as omni_package
    except ImportError:
        return False, "omni_xpu_kernel not available"
    if getattr(omni_package, "__xpu_target__", None) != "dg2":
        return False, "A770/DG2-only route"

    try:
        import comfy.ops as comfy_ops
        from comfy.quant_ops import QuantizedTensor
        from comfy_kitchen.tensor import w4a8_int8 as layout_mod
    except ImportError as exc:
        return False, f"imports unavailable ({exc})"

    steps = []
    if _install_mixed_precision_ops(comfy_ops, QuantizedTensor):
        steps.append("weight_only_quant")
    if _install_activation_dtype(layout_mod):
        steps.append("act_dtype")

    if not steps:
        return False, "nothing installed"
    log.info(
        "[OmniXPU] A770: asym_w4a8_int8 encoder enabled (%s) -- preserving native VBAR path",
        ", ".join(steps),
    )
    return True, ""


def install():
    return apply()
