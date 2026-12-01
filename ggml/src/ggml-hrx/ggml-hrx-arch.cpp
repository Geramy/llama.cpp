#include "ggml-hrx-arch.h"

#include "ggml-impl.h"

#include <cctype>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static constexpr bool ggml_hrx_pow2(int64_t v) {
    return v > 0 && (v & (v - 1)) == 0;
}

// The limits follow from the kernel layouts.
static constexpr bool ggml_hrx_tune_valid(const ggml_hrx_tune & t, uint32_t matrix_formats) {
    for (int i = 0; i < GGML_TYPE_COUNT; ++i) {
        const ggml_hrx_matrix_format format = t.mul_mat_precision.prefill_format[i];
        if ((int) format < 0 || format >= GGML_HRX_MATRIX_FORMAT_COUNT || (matrix_formats & ggml_hrx_matrix_format_bit(format)) == 0) {
            return false;
        }
    }
    for (int i = 0; i < GGML_TYPE_COUNT; ++i) {
        const ggml_hrx_mul_mat_vec_tune & mv = t.mul_mat_vec[i];
        if (mv.max_cols < 1 || mv.max_cols > 8 || mv.rows < 1 || mv.rows > 32 || mv.read_ahead_cols < 0 ||
            mv.read_ahead_cols > 8 || mv.xs_max_k < 256 || mv.xs_max_k > 4096 || mv.xs_wg_per_cu < 1 ||
            mv.xs_depth < 1 || mv.xs_depth > 4 || mv.rows_per_wave < 1 || mv.rows_per_wave > 4 ||
            mv.vec_depth < 1 || mv.vec_depth > 4 || mv.split_rows < 0 || mv.split_k < 1 || mv.rows % mv.split_k != 0) {
            return false;
        }
    }
    const ggml_hrx_mul_mat_xk_tune & xk = t.mul_mat_xk;
    if (xk.max_slots < 4 || xk.max_slots > 32 || xk.rows < 1 || xk.rows > 128 || xk.depth < 1 || xk.depth > 4 || xk.int8_min_cols < 2 || xk.int8_min_cols > 9 || xk.int8_slots < 4 ||
        xk.int8_slots > 64 || xk.int8_rows < 1 || xk.int8_rows > 128) {
        return false;
    }
    if (t.soft_max_values_per_lane < 1) {
        return false;
    }
    const bool wg_size = t.elementwise_wg_size >= 64 && t.elementwise_wg_size <= 1024 && t.elementwise_wg_size % 64 == 0 &&
                         t.norm_wg_size >= 64 && t.norm_wg_size <= 1024 && t.norm_wg_size % 64 == 0;
    const bool stream  = t.stream_wg_per_cu >= 0 && t.stream_wg_per_cu <= 16;
    const bool concat  = t.concat_tile == 16 || t.concat_tile == 32 || t.concat_tile == 64;
    const bool rms_lanes = t.rms_norm_lanes_max == 16 || t.rms_norm_lanes_max == 32 || t.rms_norm_lanes_max == 64;
    // The rows kernel has at most 8 vectors of 4 values for each lane.
    const bool rms_rows  = t.rms_norm_rows_max <= 2048 && t.rms_norm_rows_max <= 32 * t.rms_norm_lanes_max;
    const bool gdn       = ggml_hrx_pow2(t.gated_delta_net_lanes) && t.gated_delta_net_lanes >= 4 &&
                           t.gated_delta_net_lanes <= 64 && t.gated_delta_net_chains >= 1 && t.gated_delta_net_chains <= 8;
    return wg_size && concat && stream && rms_rows && rms_lanes && gdn;
}

// Tuned on gfx1151.
static constexpr ggml_hrx_tune ggml_hrx_tune_rdna3_5 = [] {
    ggml_hrx_tune t = {};
    t.nodes_per_submit   = 64;
    t.nodes_first_submit = 8;
    t.mapped_readback    = false;
    for (int i = 0; i < GGML_TYPE_COUNT; ++i) {
        t.mul_mat_vec[i] = {
            /* .max_cols        = */ 8,
            /* .rows            = */ 8,
            /* .read_ahead_cols = */ 2,
            /* .xs_max_k        = */ 4096,
            /* .xs_wg_per_cu    = */ 4,
            /* .xs_depth        = */ 2,
            /* .rows_per_wave   = */ 1,
            /* .vec_depth       = */ 2,
            /* .split_rows      = */ 64,
            /* .split_k         = */ 8,
            /* .int8_act        = */ 0,
        };
    }
    // The workgroup fills the IQ3_S grid table in LDS. Larger workgroups fill it less often.
    t.mul_mat_vec[GGML_TYPE_IQ3_S].rows = 16;
    t.elementwise_wg_size    = 256;
    t.norm_wg_size           = 256;
    t.concat_tile            = 32;
    t.stream_wg_per_cu       = 0;
    t.mul_mat_wmma_wide_min_cols = 128;
    t.mul_mat_wmma_c256          = 1;
    t.rms_norm_rows_max      = 2048;
    t.rms_norm_lanes_max     = 64;
    t.gated_delta_net_lanes  = 4;
    t.gated_delta_net_chains = 4;
    t.fa_target_workgroups   = 32;
    t.fa_many_tiles          = 64;
    t.fa_long_kv_subblocks   = 64;
    t.fa_mid_kv_subblocks    = 16;
    t.fa_small_batch         = 8;
    t.fa_split_waves         = 4;
    t.fa_min_split_subblocks = 8;
    t.fa_max_splits          = 32;
    t.mul_mat_xk             = { /* .max_slots = */ 24, /* .rows = */ 24, /* .depth = */ 2,
                           /* .int8_min_cols = */ 5, /* .int8_slots = */ 32, /* .int8_rows = */ 16 };
    t.soft_max_values_per_lane = 8;
    return t;
}();

// Untuned. These families use the RDNA3.5 values.
static constexpr ggml_hrx_tune ggml_hrx_tune_rdna3 = ggml_hrx_tune_rdna3_5;
static constexpr ggml_hrx_tune ggml_hrx_tune_rdna4 = ggml_hrx_tune_rdna3_5;

// Tuned on gfx1201.
static constexpr ggml_hrx_tune ggml_hrx_tune_gfx1201 = [] {
    ggml_hrx_tune t = ggml_hrx_tune_rdna4;
    t.nodes_per_submit = 256;
    // hrx_stream_copy_d2h over the host link is slow. A device copy to mapped host memory is faster.
    t.mapped_readback  = true;
    for (int i = 0; i < GGML_TYPE_COUNT; ++i) {
        t.mul_mat_vec[i].xs_wg_per_cu  = 2;
        t.mul_mat_vec[i].rows_per_wave = 2;
    }
    // A dispatch that fills all wave slots of the device costs approximately 30 us more on gfx1201.
    // 4 workgroups of 256 lanes for each CU use half of the slots.
    t.stream_wg_per_cu = 4;
    // The integer dot decode kernels are faster on gfx1201.
    for (int i = 0; i < GGML_TYPE_COUNT; ++i) {
        t.mul_mat_vec[i].int8_act = 1;
    }
    t.mul_mat_xk.rows  = 16;
    t.mul_mat_xk.int8_min_cols = 3;
    return t;
}();

// The formats that compile for the matrix-op motifs of each family.
static constexpr uint32_t GGML_HRX_FORMATS_GFX11 = ggml_hrx_matrix_format_bit(GGML_HRX_MATRIX_FORMAT_F16) | ggml_hrx_matrix_format_bit(GGML_HRX_MATRIX_FORMAT_BF16) |
                                                   ggml_hrx_matrix_format_bit(GGML_HRX_MATRIX_FORMAT_I8) | ggml_hrx_matrix_format_bit(GGML_HRX_MATRIX_FORMAT_I4);
static constexpr uint32_t GGML_HRX_FORMATS_GFX12 = GGML_HRX_FORMATS_GFX11 | ggml_hrx_matrix_format_bit(GGML_HRX_MATRIX_FORMAT_FP8) |
                                                   ggml_hrx_matrix_format_bit(GGML_HRX_MATRIX_FORMAT_BF8);

static constexpr uint32_t GGML_HRX_WG_32BIT = UINT32_MAX;
// Architected workgroup ids pack y and z into one 32-bit register.
static constexpr uint32_t GGML_HRX_WG_16BIT = 65536;

static constexpr ggml_hrx_arch ggml_hrx_archs[] = {
    // RDNA3. Untuned.
    { "gfx1100", "gfx1100", true, true, GGML_HRX_MATRIX_OP_WMMA_GFX11, GGML_HRX_FORMATS_GFX11, GGML_HRX_WG_32BIT, &ggml_hrx_tune_rdna3 },
    { "gfx1101", "gfx1101", true, true, GGML_HRX_MATRIX_OP_WMMA_GFX11, GGML_HRX_FORMATS_GFX11, GGML_HRX_WG_32BIT, &ggml_hrx_tune_rdna3 },
    { "gfx1102", "gfx1102", true, true, GGML_HRX_MATRIX_OP_WMMA_GFX11, GGML_HRX_FORMATS_GFX11, GGML_HRX_WG_32BIT, &ggml_hrx_tune_rdna3 },
    { "gfx1103", "gfx1103", true, true, GGML_HRX_MATRIX_OP_WMMA_GFX11, GGML_HRX_FORMATS_GFX11, GGML_HRX_WG_32BIT, &ggml_hrx_tune_rdna3 },
    // RDNA3.5. Only gfx1151 is tuned.
    { "gfx1150", "gfx1150", true, true, GGML_HRX_MATRIX_OP_WMMA_GFX11, GGML_HRX_FORMATS_GFX11, GGML_HRX_WG_32BIT, &ggml_hrx_tune_rdna3_5 },
    { "gfx1151", "gfx1151", true, true, GGML_HRX_MATRIX_OP_WMMA_GFX11, GGML_HRX_FORMATS_GFX11, GGML_HRX_WG_32BIT, &ggml_hrx_tune_rdna3_5 },
    { "gfx1152", "gfx1152", true, true, GGML_HRX_MATRIX_OP_WMMA_GFX11, GGML_HRX_FORMATS_GFX11, GGML_HRX_WG_32BIT, &ggml_hrx_tune_rdna3_5 },
    // RDNA4. Only gfx1201 is tuned.
    { "gfx1200", "gfx1200", true, true, GGML_HRX_MATRIX_OP_WMMA_GFX12, GGML_HRX_FORMATS_GFX12, GGML_HRX_WG_16BIT, &ggml_hrx_tune_rdna4 },
    { "gfx1201", "gfx1201", true, true, GGML_HRX_MATRIX_OP_WMMA_GFX12, GGML_HRX_FORMATS_GFX12, GGML_HRX_WG_16BIT, &ggml_hrx_tune_gfx1201 },
};

static constexpr bool ggml_hrx_archs_valid() {
    for (const ggml_hrx_arch & arch : ggml_hrx_archs) {
        if (!ggml_hrx_tune_valid(*arch.tune, arch.matrix_formats)) {
            return false;
        }
    }
    return true;
}
static_assert(ggml_hrx_archs_valid(), "ggml_hrx_tune value out of range");

const ggml_hrx_arch * ggml_hrx_arch_find(const char * name) {
    for (const ggml_hrx_arch & arch : ggml_hrx_archs) {
        if (std::strcmp(arch.name, name) == 0) {
            return &arch;
        }
    }
    return nullptr;
}

static const char * const ggml_hrx_matrix_format_names[GGML_HRX_MATRIX_FORMAT_COUNT] = { "f16", "bf16", "fp8", "bf8", "i8", "i4" };

const char * ggml_hrx_matrix_format_name(ggml_hrx_matrix_format format) {
    return ggml_hrx_matrix_format_names[format];
}

static bool ggml_hrx_str_ieq(const std::string & a, const char * b) {
    if (a.size() != std::strlen(b)) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::tolower((unsigned char) a[i]) != std::tolower((unsigned char) b[i])) {
            return false;
        }
    }
    return true;
}

static std::vector<std::string> ggml_hrx_split_list(const char * s) {
    std::vector<std::string> out;
    std::string              item;
    for (; *s != '\0'; ++s) {
        if (*s == ',') {
            out.push_back(item);
            item.clear();
        } else {
            item += *s;
        }
    }
    out.push_back(item);
    return out;
}

// GGML_HRX_MM_FORMAT is a list of items. An item is a format name for all weight types or type=format for one type.
static void ggml_hrx_apply_env_format(const ggml_hrx_arch & arch, ggml_hrx_tune * tune) {
    const char * env = std::getenv("GGML_HRX_MM_FORMAT");
    if (env == nullptr || env[0] == '\0') {
        return;
    }
    for (const std::string & item : ggml_hrx_split_list(env)) {
        const size_t eq = item.find('=');
        const std::string fname = eq == std::string::npos ? item : item.substr(eq + 1);
        int format = -1;
        for (int f = 0; f < GGML_HRX_MATRIX_FORMAT_COUNT; ++f) {
            if (ggml_hrx_str_ieq(fname, ggml_hrx_matrix_format_names[f])) {
                format = f;
            }
        }
        if (format < 0) {
            GGML_LOG_WARN("ggml_hrx: GGML_HRX_MM_FORMAT: unknown format '%s'\n", fname.c_str());
            continue;
        }
        if ((arch.matrix_formats & ggml_hrx_matrix_format_bit((ggml_hrx_matrix_format) format)) == 0) {
            GGML_LOG_WARN("ggml_hrx: GGML_HRX_MM_FORMAT: %s has no %s matrix ops, the tune value stays\n", arch.name, fname.c_str());
            continue;
        }
        bool found = eq == std::string::npos;
        for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
            if (eq == std::string::npos) {
                tune->mul_mat_precision.prefill_format[t] = (ggml_hrx_matrix_format) format;
            } else if (ggml_hrx_str_ieq(item.substr(0, eq), ggml_type_name((ggml_type) t))) {
                tune->mul_mat_precision.prefill_format[t] = (ggml_hrx_matrix_format) format;
                found = true;
            }
        }
        if (!found) {
            GGML_LOG_WARN("ggml_hrx: GGML_HRX_MM_FORMAT: unknown type in '%s'\n", item.c_str());
        }
    }
}

// GGML_HRX_MM_ACT_I8 is 0, 1 or a list of vec and xk.
static void ggml_hrx_apply_env_act_i8(ggml_hrx_tune * tune) {
    const char * env = std::getenv("GGML_HRX_MM_ACT_I8");
    if (env == nullptr || env[0] == '\0') {
        return;
    }
    bool vec = false;
    bool xk  = false;
    for (const std::string & item : ggml_hrx_split_list(env)) {
        if (item == "1") {
            vec = xk = true;
        } else if (ggml_hrx_str_ieq(item, "vec")) {
            vec = true;
        } else if (ggml_hrx_str_ieq(item, "xk")) {
            xk = true;
        } else if (item != "0") {
            GGML_LOG_WARN("ggml_hrx: GGML_HRX_MM_ACT_I8: unknown item '%s'\n", item.c_str());
        }
    }
    tune->mul_mat_precision.act_int8_vec = vec;
    tune->mul_mat_precision.act_int8_xk  = xk;
}

void ggml_hrx_tune_apply_env(const ggml_hrx_arch & arch, ggml_hrx_tune * tune) {
    ggml_hrx_apply_env_format(arch, tune);
    ggml_hrx_apply_env_act_i8(tune);
}
