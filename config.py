import os


class Config:
    """Feature flags controlled via environment variables.

    Generic XPU operators are selected by comfy_kitchen and therefore do not
    have custom-node flags here.  Legacy global workarounds are opt-in.
    """

    def __init__(self):
        master = os.environ.get("OMNIXPU_ENABLE", "1") != "0"
        self.attention = master and os.environ.get("OMNIXPU_ATTENTION", "1") != "0"
        self.sparse_attention = master and os.environ.get("OMNIXPU_SPARSE_ATTENTION", "1") != "0"
        self.rotary = master and os.environ.get("OMNIXPU_ROTARY", "1") != "0"
        self.rms_rope = master and os.environ.get("OMNIXPU_RMS_ROPE", "1") != "0"
        self.norm = master and os.environ.get("OMNIXPU_NORM", "1") != "0"
        self.h3_rms_modulation = (
            master
            # Opt-in: the fused H3 norm+modulation kernel measured only ~0.5%
            # end-to-end on A770 (135.6 s vs 136.3 s over a 6-step ref2va run)
            # while running a different numeric path than the eager chain, so
            # the stock path stays the default.
            and os.environ.get("OMNIXPU_H3_RMS_MODULATION", "0") != "0"
        )
        self.fp8_gemm = master and os.environ.get("OMNIXPU_FP8_GEMM", "1") != "0"
        self.quantized_matmul = (
            master and os.environ.get("OMNIXPU_QUANTIZED_MATMUL", "1") != "0"
        )
        self.h3_te_int8_cr = (
            master and os.environ.get("OMNIXPU_H3_TE_INT8_CR", "0") == "1"
        )
        self.int8_ffn = master and os.environ.get("OMNIXPU_INT8_FFN", "1") != "0"
        self.int4_gemm = master and os.environ.get("OMNIXPU_INT4_GEMM", "1") != "0"
        self.lora_memory = (
            master and os.environ.get("OMNIXPU_LORA_MEMORY", "1") != "0"
        )
        self.seedvr_ada_reshape = (
            master
            and os.environ.get("OMNIXPU_SEEDVR_ADA_RESHAPE", "1") != "0"
        )
        self.seedvr_capacity = (
            master
            and os.environ.get("OMNIXPU_SEEDVR_CAPACITY", "1") != "0"
        )
        self.seedvr_cat_pad = (
            master
            and os.environ.get("OMNIXPU_SEEDVR_CAT_PAD", "1") != "0"
        )
        self.seedvr_vae_cpu_stage = (
            master
            and os.environ.get("OMNIXPU_SEEDVR_VAE_CPU_STAGE", "1") != "0"
        )
        self.large_video_preprocess = (
            master
            and os.environ.get("OMNIXPU_LARGE_VIDEO_PREPROCESS", "1") != "0"
        )
        self.dynamic_vram_boundary_trim = (
            master
            and os.environ.get("OMNIXPU_DYNAMIC_VRAM_BOUNDARY_TRIM", "1") != "0"
        )
        self.int8_direct_cast = (
            master and os.environ.get("OMNIXPU_INT8_DIRECT_CAST", "0") != "0"
        )
        self.int8_patch_cache = (
            master and os.environ.get("OMNIXPU_INT8_PATCH_CACHE", "0") != "0"
        )
        self.w4a8_encoder = (
            master and os.environ.get("OMNIXPU_W4A8_ENCODER", "1") != "0"
        )
        self.kitchen_compat = (
            master and os.environ.get("OMNIXPU_KITCHEN_COMPAT", "1") != "0"
        )
        self.int8_native_gate = (
            master and os.environ.get("OMNIXPU_INT8_NATIVE", "1") != "0"
        )
        self.interpolate_fix = (
            master and os.environ.get("OMNIXPU_INTERPOLATE_FIX", "0") != "0"
        )
        self.median_fix = (
            master and os.environ.get("OMNIXPU_MEDIAN_FIX", "0") != "0"
        )
        self.sdp_cache_lifecycle = (
            master
            and os.environ.get("OMNIXPU_SDP_CACHE_AUTOCLEAR", "1")
            .strip().lower()
            not in ("keep", "0", "false", "no", "off")
        )
        self.sampling_prefetch = (
            master
            and os.environ.get("OMNIXPU_H3_SAMPLING_PREFETCH", "1") != "0"
        )
        self.cast_buffer_lifetime = (
            master
            and os.environ.get("OMNIXPU_CAST_BUFFER_LIFETIME", "1") != "0"
        )
        self.host_kv_cache = (
            master
            and os.environ.get("OMNIXPU_HOST_KV_CACHE", "1") != "0"
        )
        self.qwen21_cache_compat = (
            master
            and os.environ.get("OMNIXPU_QWEN21_CACHE_COMPAT", "1") != "0"
        )
        self.qwen_image21_qkv = (
            master
            and os.environ.get("OMNIXPU_QWEN_IMAGE21_QKV", "0") == "1"
        )
        self.minimax_compat = (
            master
            and os.environ.get("OMNIXPU_MINIMAX_COMPAT", "1") != "0"
        )
        self.moss_image_compat = (
            master
            and os.environ.get("OMNIXPU_MOSS_IMAGE_COMPAT", "1") != "0"
        )
        self.qwen3vl_compat = (
            master
            and os.environ.get("OMNIXPU_QWEN3VL_COMPAT", "1") != "0"
        )
        self.writable_weights = (
            master
            and os.environ.get("OMNIXPU_WRITABLE_WEIGHTS", "1") != "0"
        )
        self.xpu_ram_staging = (
            master
            and os.environ.get("OMNIXPU_XPU_RAM_STAGING", "1") != "0"
        )
        self.qwen35_gdn_prefill_fp32_fix = (
            master
            and os.environ.get("OMNIXPU_QWEN35_GDN_PREFILL_FP32_FIX", "1") != "0"
        )


config = Config()
