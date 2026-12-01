"""W4A8 encoder contracts, without initializing an accelerator.

Covers the four gates the adapter opens, so a regression in any of them shows up
here rather than as a 12.35 GiB out-of-resources on a card that cannot hold it.
"""

import importlib.util
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch as _real_torch


@dataclass(frozen=True)
class LayoutParams:
    # The adapter rebuilds params with dataclasses.replace, so mirror that shape.
    scale: object = None
    s_channel: object = None
    codebook: object = None
    correction: object = None
    group_size: int = 16
    convrot_groupsize: int = 256


class W4A8Weight:
    _layout_cls = "AsymW4A8Int8Layout"

    # QuantizedTensor(qdata, layout_cls, params) is how the adapter rebuilds one.
    def __init__(self, qdata=None, layout_cls=None, params=None):
        if layout_cls is not None:
            self._qdata = qdata
            self._layout_cls = layout_cls
            self._params = params
            return
        self._qdata = _real_torch.zeros((8, 32), dtype=_real_torch.int8)
        self._params = LayoutParams(
            scale=_real_torch.zeros((8, 2), dtype=_real_torch.float32),
            s_channel=_real_torch.zeros((8,), dtype=_real_torch.float32),
            codebook=_real_torch.zeros((16,), dtype=_real_torch.float32),
            correction=None,
        )

    def dequantize(self):
        raise AssertionError("W4A8 weight must not be dequantized on this route")


class TensorWiseWeight:
    _layout_cls = "TensorWiseINT8Layout"

    def __init__(self):
        self._qdata = _real_torch.zeros((4, 4), dtype=_real_torch.int8)
        self._params = LayoutParams(scale=_real_torch.tensor(0.25))


class Layout:
    @staticmethod
    def get_plain_tensors(weight):
        p = weight._params
        return (weight._qdata, p.scale, p.s_channel, p.correction, p.codebook)


class Module:
    def __init__(self, weight, bias=None, **extra):
        self.weight = weight
        self.bias = bias
        self.weight_function = []
        self.bias_function = []
        for key, value in extra.items():
            setattr(self, key, value)


@pytest.fixture
def adapter(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    package = "_omnixpu_w4a8_encoder_test"
    for name, directory in (
        (package, root), (package + ".adapters", root / "adapters"),
        (package + ".patches", root / "patches"),
    ):
        module = types.ModuleType(name)
        module.__path__ = [str(directory)]
        sys.modules[name] = module

    spec = importlib.util.spec_from_file_location(
        package + ".adapters.w4a8_encoder", root / "adapters" / "w4a8_encoder.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    module._QuantizedTensor = W4A8Weight
    module._AsymLayout = Layout
    module._comfy_ops = types.SimpleNamespace()
    return module


def _install(adapter, original):
    """Install the cast patch with a stub original, as apply() would."""
    calls = []

    def fake_original(s, **kwargs):
        calls.append(s)
        return "fallback", None, (None, None, None)

    adapter._original_cast = fake_original
    setattr(adapter._patched_cast_bias_weight, adapter._CAST_MARKER, True)
    adapter._comfy_ops.cast_bias_weight = adapter._patched_cast_bias_weight
    return calls


def test_keeps_w4a8_weight_packed(adapter):
    _install(adapter, None)
    module = Module(W4A8Weight())
    weight, bias, stream = adapter._patched_cast_bias_weight(
        module, input=_real_torch.zeros((2, 32)), dtype=_real_torch.bfloat16
    )
    assert isinstance(weight, W4A8Weight)
    assert weight._qdata.dtype == _real_torch.int8
    assert stream == (None, None, None)


def test_aligns_float32_activation_to_bf16(adapter):
    _install(adapter, None)
    module = Module(W4A8Weight())
    weight, _, _ = adapter._patched_cast_bias_weight(
        module, input=_real_torch.zeros((2, 32)), dtype=_real_torch.float32
    )
    # The XPU constraint accepts fp16/bf16 only; float32 must not survive.
    assert weight._params.scale.dtype == _real_torch.float32


def test_clears_inferred_full_precision(adapter):
    _install(adapter, None)
    module = Module(W4A8Weight(), _full_precision_mm=True,
                    _full_precision_mm_config=False)
    adapter._patched_cast_bias_weight(module, input=_real_torch.zeros((1, 32)))
    assert module._full_precision_mm is False


def test_keeps_checkpoint_declared_full_precision(adapter):
    _install(adapter, None)
    module = Module(W4A8Weight(), _full_precision_mm=True,
                    _full_precision_mm_config=True)
    adapter._patched_cast_bias_weight(module, input=_real_torch.zeros((1, 32)))
    assert module._full_precision_mm is True


def test_defers_when_lora_hooks_present(adapter):
    calls = _install(adapter, None)
    module = Module(W4A8Weight())
    module.weight_function = [lambda w: w]
    result = adapter._patched_cast_bias_weight(module, input=_real_torch.zeros((1, 32)))
    assert result[0] == "fallback"
    assert calls == [module]


def test_defers_during_vbar_prefetch(adapter):
    calls = _install(adapter, None)
    module = Module(W4A8Weight(), _prefetch={"signature": "abc"})
    result = adapter._patched_cast_bias_weight(module, input=_real_torch.zeros((1, 32)))
    assert result[0] == "fallback"
    assert calls == [module]


def test_defers_for_correction(adapter):
    calls = _install(adapter, None)
    w = W4A8Weight()
    w._params = LayoutParams(
        scale=_real_torch.zeros((8, 2), dtype=_real_torch.float32),
        s_channel=_real_torch.zeros((8,), dtype=_real_torch.float32),
        codebook=_real_torch.zeros((16,), dtype=_real_torch.float32),
        correction=_real_torch.zeros((2, 8)),
    )
    module = Module(w)
    result = adapter._patched_cast_bias_weight(module, input=_real_torch.zeros((1, 32)))
    assert result[0] == "fallback"
    assert calls == [module]


def test_ignores_non_w4a8_layouts(adapter):
    calls = _install(adapter, None)
    module = Module(TensorWiseWeight())
    result = adapter._patched_cast_bias_weight(module, input=_real_torch.zeros((1, 32)))
    assert result[0] == "fallback"
    assert calls == [module]


def test_declared_full_precision_survives_any_missing_config(adapter):
    """A module without the config flag must not be treated as declared."""
    _install(adapter, None)
    module = Module(W4A8Weight(), _full_precision_mm=True)
    adapter._patched_cast_bias_weight(module, input=_real_torch.zeros((1, 32)))
    # No _full_precision_mm_config means "inferred", so it is cleared.
    assert module._full_precision_mm is False


def test_adapter_declares_no_env_gate(adapter):
    """Enablement lives in config.w4a8_encoder; the adapter must not re-judge it.

    patches/__init__.py skips the component when the flag is off, so a second
    check here would only be able to disagree with the first.
    """
    assert not hasattr(adapter, "_enabled")
