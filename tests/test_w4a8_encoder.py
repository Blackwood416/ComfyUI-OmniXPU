"""Contracts for the A770 W4A8 text-encoder adapter and XPU dequant fallback."""

from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys
import types

import pytest
import torch


@dataclass(frozen=True)
class FakeParams:
    scale: object = None
    s_channel: object = None
    codebook: object = None
    correction: object = None


class FakeQuantizedTensor:
    _layout_cls = "AsymW4A8Int8Layout"

    def __init__(self, correction=None):
        self._qdata = torch.zeros((8, 32), dtype=torch.int8)
        self._params = FakeParams(
            scale=torch.ones((8, 2), dtype=torch.float32),
            s_channel=torch.ones((8,), dtype=torch.float32),
            codebook=torch.linspace(-1.0, 1.0, 16),
            correction=correction,
        )


def _load_w4a8_encoder():
    root = Path(__file__).resolve().parents[1]
    package = "_omnixpu_w4a8_encoder_test"
    for name, directory in (
        (package, root),
        (package + ".adapters", root / "adapters"),
        (package + ".patches", root / "patches"),
    ):
        module = types.ModuleType(name)
        module.__path__ = [str(directory)]
        sys.modules[name] = module

    spec = importlib.util.spec_from_file_location(
        package + ".adapters.w4a8_encoder",
        root / "adapters" / "w4a8_encoder.py",
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _make_fake_comfy_ops():
    def mixed_precision_ops(
        quant_config={}, compute_dtype=torch.bfloat16, full_precision_mm=False, disabled=[]
    ):
        class MixedPrecisionOps:
            class Linear:
                _disabled_formats = disabled

                def __init__(self):
                    self._full_precision_mm = full_precision_mm
                    self._full_precision_mm_config = False
                    self.quant_format = None
                    self.weight = None

                def _load_from_state_dict(
                    self, quant_format="asym_w4a8_int8", config_fp=False, weight=None
                ):
                    self.quant_format = quant_format
                    self._full_precision_mm_config = config_fp
                    if config_fp or quant_format in self._disabled_formats:
                        self._full_precision_mm = True
                    self.weight = (
                        FakeQuantizedTensor() if weight is None else weight
                    )

        return MixedPrecisionOps

    return types.SimpleNamespace(mixed_precision_ops=mixed_precision_ops)


@pytest.fixture
def adapter():
    return _load_w4a8_encoder()


def test_clears_default_full_precision_for_w4a8_text_encoder(adapter):
    ops = _make_fake_comfy_ops()
    assert adapter._install_mixed_precision_ops(
        ops, FakeQuantizedTensor, backend_available=lambda: True
    )
    mpo = ops.mixed_precision_ops({}, torch.bfloat16, full_precision_mm=True)
    layer = mpo.Linear()
    layer._load_from_state_dict(quant_format="asym_w4a8_int8", config_fp=False)
    assert layer._full_precision_mm is False


def test_clears_when_full_precision_mm_passed_positionally(adapter):
    ops = _make_fake_comfy_ops()
    assert adapter._install_mixed_precision_ops(
        ops, FakeQuantizedTensor, backend_available=lambda: True
    )
    mpo = ops.mixed_precision_ops({}, torch.bfloat16, True)
    layer = mpo.Linear()
    layer._load_from_state_dict(quant_format="asym_w4a8_int8", config_fp=False)
    assert layer._full_precision_mm is False


def test_preserves_checkpoint_declared_full_precision(adapter):
    ops = _make_fake_comfy_ops()
    adapter._install_mixed_precision_ops(
        ops, FakeQuantizedTensor, backend_available=lambda: True
    )
    mpo = ops.mixed_precision_ops({}, torch.bfloat16, full_precision_mm=True)
    layer = mpo.Linear()
    layer._load_from_state_dict(quant_format="asym_w4a8_int8", config_fp=True)
    assert layer._full_precision_mm is True


def test_preserves_full_precision_when_correction_present(adapter):
    ops = _make_fake_comfy_ops()
    adapter._install_mixed_precision_ops(
        ops, FakeQuantizedTensor, backend_available=lambda: True
    )
    mpo = ops.mixed_precision_ops({}, torch.bfloat16, full_precision_mm=True)
    layer = mpo.Linear()
    layer._load_from_state_dict(
        quant_format="asym_w4a8_int8",
        weight=FakeQuantizedTensor(correction=torch.zeros((2, 8))),
    )
    assert layer._full_precision_mm is True


def test_preserves_full_precision_for_other_formats_or_disabled(adapter):
    ops = _make_fake_comfy_ops()
    adapter._install_mixed_precision_ops(
        ops, FakeQuantizedTensor, backend_available=lambda: True
    )
    mpo_disabled = ops.mixed_precision_ops(
        {}, torch.bfloat16, full_precision_mm=True, disabled=["asym_w4a8_int8"]
    )
    layer1 = mpo_disabled.Linear()
    layer1._load_from_state_dict(quant_format="asym_w4a8_int8")
    assert layer1._full_precision_mm is True

    mpo_other = ops.mixed_precision_ops({}, torch.bfloat16, full_precision_mm=True)
    layer2 = mpo_other.Linear()
    layer2._load_from_state_dict(quant_format="int8_tensorwise")
    assert layer2._full_precision_mm is True


def test_preserves_full_precision_when_xpu_backend_unavailable(adapter):
    ops = _make_fake_comfy_ops()
    adapter._install_mixed_precision_ops(
        ops, FakeQuantizedTensor, backend_available=lambda: False
    )
    mpo = ops.mixed_precision_ops({}, torch.bfloat16, full_precision_mm=True)
    layer = mpo.Linear()
    layer._load_from_state_dict(quant_format="asym_w4a8_int8")
    assert layer._full_precision_mm is True


def test_does_not_patch_non_full_precision_ops(adapter):
    ops = _make_fake_comfy_ops()
    adapter._install_mixed_precision_ops(
        ops, FakeQuantizedTensor, backend_available=lambda: True
    )
    mpo = ops.mixed_precision_ops({}, torch.bfloat16, full_precision_mm=False)
    assert not getattr(mpo.Linear._load_from_state_dict, adapter._LOAD_MARKER, False)


def test_activation_dtype_aligns_xpu_fp32_only(adapter):
    seen = []

    def fake_forward(input_tensor, weight, bias, out_dtype):
        seen.append((input_tensor.dtype, out_dtype))
        return input_tensor

    layout_mod = types.SimpleNamespace(_w4a8_int8_forward=fake_forward)
    assert adapter._install_activation_dtype(layout_mod, backend_available=lambda: True)

    class FakeXpuTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data):
            return torch.Tensor._make_subclass(cls, data, require_grad=False)

        @property
        def device(self):
            return types.SimpleNamespace(type="xpu")

        def to(self, *args, **kwargs):
            return torch.Tensor.to(self.as_subclass(torch.Tensor), *args, **kwargs)

    w_ok = FakeQuantizedTensor()
    w_corr = FakeQuantizedTensor(correction=torch.zeros((2, 8)))

    # 1. XPU fp32 without correction -> aligned to bf16, out_dtype preserved as fp32
    layout_mod._w4a8_int8_forward(
        FakeXpuTensor(torch.zeros((2, 32), dtype=torch.float32)),
        w_ok,
        None,
        torch.float32,
    )
    # 2. CPU fp32 -> untouched
    layout_mod._w4a8_int8_forward(
        torch.zeros((2, 32), dtype=torch.float32),
        w_ok,
        None,
        torch.float32,
    )
    # 3. XPU fp32 WITH correction -> untouched (asymmetric uses eager)
    layout_mod._w4a8_int8_forward(
        FakeXpuTensor(torch.zeros((2, 32), dtype=torch.float32)),
        w_corr,
        None,
        torch.float32,
    )
    # 4. XPU fp16 -> untouched
    layout_mod._w4a8_int8_forward(
        FakeXpuTensor(torch.zeros((2, 32), dtype=torch.float16)),
        w_ok,
        None,
        torch.float16,
    )

    assert seen == [
        (torch.bfloat16, torch.float32),
        (torch.float32, torch.float32),
        (torch.float32, torch.float32),
        (torch.float16, torch.float16),
    ]


def test_install_is_idempotent(adapter):
    ops = _make_fake_comfy_ops()
    assert adapter._install_mixed_precision_ops(
        ops, FakeQuantizedTensor, backend_available=lambda: True
    )
    first_mpo = ops.mixed_precision_ops
    assert adapter._install_mixed_precision_ops(
        ops, FakeQuantizedTensor, backend_available=lambda: True
    )
    assert ops.mixed_precision_ops is first_mpo

    layout_mod = types.SimpleNamespace(_w4a8_int8_forward=lambda *a: a)
    assert adapter._install_activation_dtype(layout_mod, backend_available=lambda: True)
    first_fwd = layout_mod._w4a8_int8_forward
    assert adapter._install_activation_dtype(layout_mod, backend_available=lambda: True)
    assert layout_mod._w4a8_int8_forward is first_fwd


def test_quantized_matmul_logs_w4a8_status_once(caplog):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "_omnixpu_qmm_test", root / "adapters" / "quantized_matmul.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class FakeRegistry:
        def is_available(self, name):
            return name == "xpu"

        def get_capable_backend(self, op):
            return "xpu"

    wrapped = mod._wrap(
        lambda device=None: {"asym_w4a8_int8", "int8_tensorwise"},
        lambda: torch.device("xpu:0"),
        FakeRegistry(),
        RuntimeError,
        packed_w4_available=lambda: True,
    )

    with caplog.at_level("INFO", logger="ComfyUI-OmniXPU"):
        r1 = wrapped("xpu:0")
        r2 = wrapped("xpu:0")
    assert "asym_w4a8_int8" not in r1 and "asym_w4a8_int8" not in r2
    w4_logs = [rec.message for rec in caplog.records if "W4A8 format" in rec.message]
    assert len(w4_logs) == 1
    assert "enabled" in w4_logs[0]
