"""Compatibility bridges for MiniMax H3 ecosystem nodes."""

import functools
import logging

log = logging.getLogger("ComfyUI-OmniXPU")

_PATCH_MARKER = "_omnixpu_minimax_final_layer_compat"
_UNITS_MARKER = "_omnixpu_minimax_dynamic_units_compat"
_TE_PATCH_MARKER = "_omnixpu_te_cpu_fallback"
_TIME_EMB_MARKER = "_omnixpu_minimax_time_emb_compat"
_MOD_ROW_MARKER = "_omnixpu_minimax_mod_row_compat"


_PACK_MARKER = "_omnixpu_minimax_embed_pack_compat"


def apply():
    # 0. MiniMaxH3Model._embed_and_pack XPU boolean mask crash avoidance (PyTorch 2.15 XPU index_put bug)
    try:
        import inspect
        import re
        import textwrap
        import comfy.ldm.minimax.model as mmm
        target_cls = getattr(mmm, "MiniMaxH3Model", None) or getattr(mmm, "MiniMaxH3", None)
        orig_pack = getattr(target_cls, "_embed_and_pack", None) if target_cls is not None else None
        if orig_pack is not None and not getattr(orig_pack, _PACK_MARKER, False):
            src = textwrap.dedent(inspect.getsource(orig_pack))
            pat_v = re.compile(
                r"^([ \t]*)all_video_rows\[~img_update\]\s*=\s*cond_video_rows[ \t]*\r?\n"
                r"\1all_video_rows\[img_update\]\s*=\s*video_rows[ \t]*$",
                re.MULTILINE,
            )
            pat_a = re.compile(
                r"^([ \t]*)all_audio_rows\[~audio_update\]\s*=\s*cond_audio_rows[ \t]*\r?\n"
                r"\1all_audio_rows\[audio_update\]\s*=\s*audio_rows[ \t]*$",
                re.MULTILINE,
            )

            def _replace_v(m):
                ind = m.group(1)
                return (
                    f"{ind}if device.type == \"xpu\":\n"
                    f"{ind}    all_video_rows.index_copy_(0, torch.nonzero(~img_update).reshape(-1), cond_video_rows)\n"
                    f"{ind}    all_video_rows.index_copy_(0, torch.nonzero(img_update).reshape(-1), video_rows)\n"
                    f"{ind}else:\n"
                    f"{ind}    all_video_rows[~img_update] = cond_video_rows\n"
                    f"{ind}    all_video_rows[img_update] = video_rows"
                )

            def _replace_a(m):
                ind = m.group(1)
                return (
                    f"{ind}if device.type == \"xpu\":\n"
                    f"{ind}    all_audio_rows.index_copy_(0, torch.nonzero(~audio_update).reshape(-1), cond_audio_rows)\n"
                    f"{ind}    all_audio_rows.index_copy_(0, torch.nonzero(audio_update).reshape(-1), audio_rows)\n"
                    f"{ind}else:\n"
                    f"{ind}    all_audio_rows[~audio_update] = cond_audio_rows\n"
                    f"{ind}    all_audio_rows[audio_update] = audio_rows"
                )

            src_mod, count_v = pat_v.subn(_replace_v, src)
            src_mod, count_a = pat_a.subn(_replace_a, src_mod)
            if count_v == 1 and count_a == 1:
                g = mmm.__dict__.copy()
                l = {}
                exec(src_mod, g, l)
                setattr(l["_embed_and_pack"], _PACK_MARKER, True)
                target_cls._embed_and_pack = l["_embed_and_pack"]
                log.info("[OmniXPU] MiniMax H3 _embed_and_pack safe XPU index_copy applied")
            else:
                log.warning(
                    "[OmniXPU] MiniMax H3 _embed_and_pack mask pattern mismatch "
                    "(video=%d, audio=%d); safe XPU index_copy NOT applied",
                    count_v, count_a,
                )
    except Exception as exc:
        log.warning("[OmniXPU] MiniMax H3 _embed_and_pack compat skipped: %s", exc)

    # 0b. MiniMaxH3Model._time_embedding & _mod_row safe XPU embedding lookup (PyTorch 2.15 XPU 2D index bug)
    try:
        import torch
        import torch.nn.functional as F
        import comfy.ldm.minimax.model as mmm
        import comfy.model_management as mm

        target_cls = getattr(mmm, "MiniMaxH3Model", None) or getattr(mmm, "MiniMaxH3", None)
        orig_time_emb = getattr(target_cls, "_time_embedding", None) if target_cls is not None else None
        if orig_time_emb is not None and not getattr(orig_time_emb, _TIME_EMB_MARKER, False):
            def _safe_time_embedding(self, unique_t, device, dtype):
                if getattr(self, "use_adaln_curves", False) and device.type == "xpu":
                    t_vals = torch.tensor(unique_t, dtype=torch.float32, device=device)
                    table = mm.cast_to(self.adaln_t_table, device=device)
                    pos = t_vals.clamp(0.0, 1.0) * (table.shape[0] - 1)
                    i0 = pos.floor().long().clamp(max=table.shape[0] - 2)
                    b0 = F.embedding(i0, table)
                    b1 = F.embedding(i0 + 1, table)
                    return torch.lerp(b0, b1, (pos - i0).unsqueeze(1))
                return orig_time_emb(self, unique_t, device, dtype)

            setattr(_safe_time_embedding, _TIME_EMB_MARKER, True)
            target_cls._time_embedding = _safe_time_embedding
            log.info("[OmniXPU] MiniMax H3 _time_embedding safe XPU embedding lookup applied")

        orig_mod_row = getattr(mmm, "_mod_row", None)
        if orig_mod_row is not None and not getattr(orig_mod_row, _MOD_ROW_MARKER, False):
            def _safe_mod_row(vecs, row, dtype):
                if isinstance(row, torch.Tensor) and vecs.device.type == "xpu" and vecs.ndim == 2:
                    return F.embedding(row.long(), vecs).to(dtype)
                return orig_mod_row(vecs, row, dtype)

            setattr(_safe_mod_row, _MOD_ROW_MARKER, True)
            mmm._mod_row = _safe_mod_row
            log.info("[OmniXPU] MiniMax H3 _mod_row safe XPU embedding lookup applied")
    except Exception as exc:
        log.warning("[OmniXPU] MiniMax H3 _time_embedding/_mod_row compat skipped: %s", exc)

    # 1. FinalLayer.forward compatibility for legacy 4-arg callers (e.g., TE-Speed-MiniMaxH3)
    try:
        import comfy.ldm.minimax.model as mmm
        orig = getattr(mmm.FinalLayer, "forward", None)
        if orig is not None and not getattr(orig, _PATCH_MARKER, False):
            @functools.wraps(orig)
            def forward(self, x, t_emb, video_seg, audio_seg, sigma=None, sample_sigmas=None, shifts=None, *args, **kwargs):
                # Precompiled acceleration nodes (e.g., TE-Speed-MiniMaxH3) invoke FinalLayer.forward
                # with the legacy 4 positional arguments (x, t_emb, video_seg, audio_seg).
                # For standard MiniMax H3 models (n == 1), sigma, sample_sigmas and shifts are unused.
                return orig(self, x, t_emb, video_seg, audio_seg, sigma, sample_sigmas, shifts, *args, **kwargs)

            setattr(forward, _PATCH_MARKER, True)
            mmm.FinalLayer.forward = forward
            log.info("[OmniXPU] MiniMax H3 FinalLayer 4-arg legacy compatibility applied")
    except Exception as exc:
        log.warning("[OmniXPU] MiniMax H3 FinalLayer compat skipped: %s", exc)

    # 2. DynamicVRAM unit segmentation for MiniMaxH3
    try:
        import comfy.model_base as mb
        if hasattr(mb, "MiniMaxH3") and not getattr(mb.MiniMaxH3, _UNITS_MARKER, False):
            def get_dynamic_vram__units(self):
                diffusion_model = getattr(self, "diffusion_model", None)
                blocks = getattr(diffusion_model, "blocks", None)
                if blocks is not None:
                    return list(blocks), []
                return [], []

            setattr(mb.MiniMaxH3, _UNITS_MARKER, True)
            mb.MiniMaxH3.get_dynamic_vram__units = get_dynamic_vram__units
            log.info("[OmniXPU] MiniMax H3 DynamicVRAM units registered")
    except Exception as exc:
        log.warning("[OmniXPU] MiniMax H3 DynamicVRAM units skipped: %s", exc)

    # 3. Safe CPU caching for TE-Speed-MiniMaxH3 on 16GB cards
    try:
        import sys
        for mod in list(sys.modules.values()):
            te_cls = getattr(mod, "TESpeedMiniMaxH3", None)
            if te_cls is not None:
                orig_patch = getattr(te_cls, "patch", None)
                if orig_patch is not None and not getattr(orig_patch, _TE_PATCH_MARKER, False):
                    @functools.wraps(orig_patch)
                    def te_patch(self, model, processing_control_value, processing_percent_1, processing_percent_2, mcs, device, mode):
                        if device == "gpu":
                            log.info("[OmniXPU] Routing TE-Speed cache device to CPU to avoid VRAM overcommit on A770 16GB")
                            device = "cpu"
                        return orig_patch(self, model, processing_control_value, processing_percent_1, processing_percent_2, mcs, device, mode)

                    setattr(te_patch, _TE_PATCH_MARKER, True)
                    te_cls.patch = te_patch
                    log.info("[OmniXPU] TE-Speed-MiniMaxH3 safe CPU caching adapter applied")
                    break
    except Exception as exc:
        log.warning("[OmniXPU] TE-Speed safe CPU caching adapter skipped: %s", exc)

    return True, None
