#pragma once

#include "ggml.h"

#include <cstdint>

enum ggml_hrx_matrix_op {
    GGML_HRX_MATRIX_OP_NONE,
    GGML_HRX_MATRIX_OP_WMMA_GFX11,
    GGML_HRX_MATRIX_OP_WMMA_GFX12, // The operand layout is different from gfx11. The WMMA motifs have gfx12 providers.
};

// Element format of the matrix operands of the prefill matmul. The values are bit positions of ggml_hrx_arch::matrix_formats.
enum ggml_hrx_matrix_format {
    GGML_HRX_MATRIX_FORMAT_F16,
    GGML_HRX_MATRIX_FORMAT_BF16,
    GGML_HRX_MATRIX_FORMAT_FP8,
    GGML_HRX_MATRIX_FORMAT_BF8,
    GGML_HRX_MATRIX_FORMAT_I8,
    GGML_HRX_MATRIX_FORMAT_I4,
    GGML_HRX_MATRIX_FORMAT_COUNT,
};

static constexpr uint32_t ggml_hrx_matrix_format_bit(ggml_hrx_matrix_format f) {
    return 1u << (unsigned) f;
}

// Precision choices. Env GGML_HRX_MM_FORMAT and GGML_HRX_MM_ACT_I8 override them (ggml_hrx_tune_apply_env).
struct ggml_hrx_mul_mat_precision_tune {
    // Index: the weight tensor type. The element format of the matrix-op prefill matmul. A type without a kernel in the format uses F16.
    ggml_hrx_matrix_format prefill_format[GGML_TYPE_COUNT];
    bool act_int8_vec; // One input column: int8 activations and an integer dot.
    bool act_int8_xk;  // 2 to 8 input columns: the same for the xk kernels.
};

// ggml_mul_mat_vec and ggml_mul_mat_vec_xs.
struct ggml_hrx_mul_mat_vec_tune {
    int64_t max_cols;        // At most 8. More input columns use the tiled kernels.
    int64_t rows;            // At most 32. Weight rows of a workgroup, one wave each.
    int64_t read_ahead_cols; // The vec kernel reads ahead only for this many input columns or fewer.
    int64_t xs_max_k;        // At most 4096. The vec_xs kernel keeps 16 superblocks of activations in registers.
    int64_t xs_wg_per_cu;
    int64_t xs_depth;        // At most 4. Pipeline depth of the vec_xs row passes.
    // Decode block: the vec kernel for one input column.
    int64_t rows_per_wave;   // At most 4. Weight rows that one wave reads per pass of the activations. 1 uses the base vec kernel.
    int64_t vec_depth;       // At most 4. Pipeline depth of the vec kernels.
    int64_t split_rows;      // Matrices with this many rows or fewer use the split-K kernel. 0 disables it.
    int64_t split_k;         // Waves that share the K range of one row. Divides rows.
    int64_t int8_act;        // 1: the decode kernel of Q4_K and Q5_K uses int8 activations and integer dot products. 2: IQ4_XS too.
};

// ggml_mul_mat_xk: matvec for 2 to 8 input columns.
struct ggml_hrx_mul_mat_xk_tune {
    int64_t max_slots; // 4 to 32. Superblocks of one K chunk. A workgroup has 16 lanes for each.
    int64_t rows;      // At most 128. Weight rows of a workgroup. The stage of 12288 values can limit it.
    int64_t depth;     // At most 4. Pipeline depth of the row passes.
    // Integer dot kernels (int8 activations). int8_min_cols 9 or more turns them off.
    int64_t int8_min_cols; // 2 to 9.
    int64_t int8_slots;    // 4 to 64, at most 8 lanes of 256 per workgroup: superblocks of one K chunk.
    int64_t int8_rows;     // At most 128. Weight rows of a workgroup.
};

// Op dispatch values for one architecture.
struct ggml_hrx_tune {
    int nodes_per_submit;   // Nodes between stream flushes.
    int nodes_first_submit; // The interval starts here and doubles up to nodes_per_submit.
    // get_tensor_async copies through mapped host memory instead of hrx_stream_copy_d2h.
    bool mapped_readback;

    // Index: the weight tensor type (src0).
    ggml_hrx_mul_mat_vec_tune mul_mat_vec[GGML_TYPE_COUNT];

    int64_t elementwise_wg_size; // Multiple of 64, at most 1024.
    int64_t norm_wg_size;        // Multiple of 64, at most 1024.
    int64_t concat_tile;         // 16, 32 or 64. Square tile of the transposed concat.
    // At most 16. Workgroup limit for each CU of the grid-stride copy kernel. 0 disables this kernel.
    int64_t stream_wg_per_cu;

    // Prefill matmul: the 128-column tile kernel runs for at least this many input columns. Env GGML_HRX_WMMA_WIDE_MIN.
    int64_t mul_mat_wmma_wide_min_cols;
    // Wide tile with 256 columns and 16 waves. Env GGML_HRX_WMMA_C256.
    int64_t mul_mat_wmma_c256;

    int64_t rms_norm_rows_max;  // At most 2048.
    int64_t rms_norm_lanes_max; // 16, 32 or 64. Lanes for each row of the rows kernel.

    int64_t gated_delta_net_lanes;  // 4, 8, 16, 32 or 64. Lanes that share one state column.
    int64_t gated_delta_net_chains; // At most 8. Partial dot chains of each lane.

    int64_t fa_target_workgroups;
    int64_t fa_many_tiles;
    int64_t fa_long_kv_subblocks;
    int64_t fa_mid_kv_subblocks;
    int64_t fa_small_batch;
    int64_t fa_split_waves;
    int64_t fa_min_split_subblocks;
    int64_t fa_max_splits;

    ggml_hrx_mul_mat_xk_tune mul_mat_xk;

    // SOFT_MAX: one workgroup of 64 to 1024 lanes for each row. A lane gets about this many values of a row. 1 or more.
    int64_t soft_max_values_per_lane;

    ggml_hrx_mul_mat_precision_tune mul_mat_precision;
};

struct ggml_hrx_arch {
    const char *          name;        // Architecture that the device reports.
    const char *          loom_target; // Loom AMDGPU target of the kernels.
    bool                  wave32;
    bool                  wave64;
    ggml_hrx_matrix_op    matrix_op;
    uint32_t              matrix_formats;    // Bit mask of the formats that the hardware has matrix ops for.
    uint32_t              max_workgroups_yz; // Workgroup count limit in y and z.
    const ggml_hrx_tune * tune;
};

// Returns nullptr if the backend does not support the architecture.
const ggml_hrx_arch * ggml_hrx_arch_find(const char * name);

const char * ggml_hrx_matrix_format_name(ggml_hrx_matrix_format format);

// Applies GGML_HRX_MM_FORMAT and GGML_HRX_MM_ACT_I8 to a copy of the tune of the architecture.
// A format that is not in arch.matrix_formats is rejected with one warning.
void ggml_hrx_tune_apply_env(const ggml_hrx_arch & arch, ggml_hrx_tune * tune);
