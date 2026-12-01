#pragma once

#include "kernels.generated.h"

#include <cstring>

// kernels.generated.h contains a string constant for each kernel.def in the listed
// Loom kernel sources. For example, ggml_hrx_symbol_set_rows_f32 holds "ggml_set_rows_f32".
// loomb.cmake reads the kernel.def names from the .loom files to generate these constants.
//
// The build also runs loom-link once per distinct kernel or library source to produce
// its .loomb bytecode. loomb.cmake embeds each file as a byte array in the same header
// and generates ggml_hrx_loomb_files, a table of relative filenames, byte arrays, and sizes.

namespace ggml_hrx_kernels {

// copy/cpy_f32.loom
inline constexpr const char * cpy_f32 = ggml_hrx_symbol_cpy_f32;

// copy/cpy_f32.loom
inline constexpr const char * cpy_f32_stream = ggml_hrx_symbol_cpy_f32_stream;

// rows/set_rows_f32.loom
inline constexpr const char * set_rows_f32 = ggml_hrx_symbol_set_rows_f32;

// matmul/mul_mat.loom
inline constexpr const char * mul_mat_vec_xs = ggml_hrx_symbol_mul_mat_vec_xs;

// matmul/mul_mat.loom
inline constexpr const char * mul_mat_tiled = ggml_hrx_symbol_mul_mat_tiled;

// matmul/mul_mat_wmma.loom
inline constexpr const char * mul_mat_wmma = ggml_hrx_symbol_mul_mat_wmma;

// copy/concat_f32.loom
inline constexpr const char * concat_f32 = ggml_hrx_symbol_concat_f32;

// copy/concat_f32.loom
inline constexpr const char * concat_f32_tiled = ggml_hrx_symbol_concat_f32_tiled;

// copy/pad_f32.loom
inline constexpr const char * pad_f32 = ggml_hrx_symbol_pad_f32;

// elementwise/binary_f32.loom
inline constexpr const char * binary_f32_rows = ggml_hrx_symbol_binary_f32_rows;

// elementwise/binary_f32.loom
inline constexpr const char * binary_f32 = ggml_hrx_symbol_binary_f32;

// elementwise/swiglu_f32.loom
inline constexpr const char * swiglu_f32 = ggml_hrx_symbol_swiglu_f32;

// elementwise/swiglu_f32.loom
inline constexpr const char * swiglu_f32_rows = ggml_hrx_symbol_swiglu_f32_rows;

// elementwise/unary_f32.loom
inline constexpr const char * unary_f32 = ggml_hrx_symbol_unary_f32;

// elementwise/unary_f32.loom
inline constexpr const char * unary_f32_rows = ggml_hrx_symbol_unary_f32_rows;

// norm/l2_norm_f32.loom
inline constexpr const char * l2_norm_f32 = ggml_hrx_symbol_l2_norm_f32;

// norm/rms_norm_f32.loom
inline constexpr const char * rms_norm_f32_rows = ggml_hrx_symbol_rms_norm_f32_rows;

// norm/rms_norm_f32.loom
inline constexpr const char * rms_norm_f32 = ggml_hrx_symbol_rms_norm_f32;

// norm/rms_norm_f32.loom
inline constexpr const char * rms_norm_f32_wg = ggml_hrx_symbol_rms_norm_f32_wg;

// rope/rope_f32.loom
inline constexpr const char * rope_f32 = ggml_hrx_symbol_rope_f32;

// rows/get_rows_f32.loom
inline constexpr const char * get_rows_f32 = ggml_hrx_symbol_get_rows_f32;

// rows/get_rows_f32.loom
inline constexpr const char * get_rows_f32_rows = ggml_hrx_symbol_get_rows_f32_rows;

// rows/get_rows_f32.loom
inline constexpr const char * get_rows_f32_stream = ggml_hrx_symbol_get_rows_f32_stream;

// rows/get_rows_q4_k.loom
inline constexpr const char * get_rows_q4_k = ggml_hrx_symbol_get_rows_q4_k;

// softmax/soft_max_f32.loom
inline constexpr const char * soft_max_f32 = ggml_hrx_symbol_soft_max_f32;

// matmul/mul_mat.loom
inline constexpr const char * mul_mat_vec = ggml_hrx_symbol_mul_mat_vec;

// matmul/x_f16.loom
inline constexpr const char * x_f16_mul_mat_x_f16 = ggml_hrx_symbol_x_f16_mul_mat_x_f16;

// matmul/mul_mat_wmma.loom
inline constexpr const char * mul_mat_wmma128 = ggml_hrx_symbol_mul_mat_wmma128;

// matmul/mul_mat_wmma.loom
inline constexpr const char * mul_mat_wmma256c = ggml_hrx_symbol_mul_mat_wmma256c;

// matmul/mul_mat.loom
inline constexpr const char * mul_mat_vec_mr = ggml_hrx_symbol_mul_mat_vec_mr;

// matmul/mul_mat.loom
inline constexpr const char * mul_mat_vec_sk = ggml_hrx_symbol_mul_mat_vec_sk;

// matmul/mul_mat_q8.loom
inline constexpr const char * mul_mat_q8_mul_mat_vec_mq = ggml_hrx_symbol_mul_mat_q8_mul_mat_vec_mq;

// matmul/mul_mat_xk.loom
inline constexpr const char * mul_mat_xk = ggml_hrx_symbol_mul_mat_xk;

// matmul/mul_mat_xk8.loom
inline constexpr const char * mul_mat_xk8_q4_k = ggml_hrx_symbol_mul_mat_xk8_q4_k;

// matmul/mul_mat_xk8.loom
inline constexpr const char * mul_mat_xk8_q5_k = ggml_hrx_symbol_mul_mat_xk8_q5_k;

// matmul/mul_mat_xk8.loom
inline constexpr const char * mul_mat_xk8_iq4_xs = ggml_hrx_symbol_mul_mat_xk8_iq4_xs;

// matmul/mul_mat_xk8.loom
inline constexpr const char * mul_mat_xk8_q6_k = ggml_hrx_symbol_mul_mat_xk8_q6_k;

// matmul/mul_mat_xk8.loom
inline constexpr const char * mul_mat_xk8_q8_0 = ggml_hrx_symbol_mul_mat_xk8_q8_0;

// matmul/mul_mat_xk8.loom
inline constexpr const char * mul_mat_xk8_iq4_nl = ggml_hrx_symbol_mul_mat_xk8_iq4_nl;

// matmul/mul_mat_xk8.loom
inline constexpr const char * mul_mat_xk8_q3_k = ggml_hrx_symbol_mul_mat_xk8_q3_k;

// matmul/q8_act.loom
inline constexpr const char * q8_act_quantize = ggml_hrx_symbol_q8_act_quantize;

// flash_attn/flash_attn_ext_f32_f16.loom
inline constexpr const char * flash_attn_ext_f32_f16 = ggml_hrx_symbol_flash_attn_ext_f32_f16;

// flash_attn/flash_attn_ext_f32_f16_wmma.loom
inline constexpr const char * flash_attn_ext_f32_f16_wmma = ggml_hrx_symbol_flash_attn_ext_f32_f16_wmma;

// flash_attn/flash_attn_ext_reduce_f32.loom
inline constexpr const char * flash_attn_ext_reduce_f32 = ggml_hrx_symbol_flash_attn_ext_reduce_f32;

// gated_delta_net/gated_delta_net_f32.loom
inline constexpr const char * gated_delta_net_f32 = ggml_hrx_symbol_gated_delta_net_f32;

// ssm_conv/ssm_conv_f32.loom
inline constexpr const char * ssm_conv_f32 = ggml_hrx_symbol_ssm_conv_f32;

// ssm_conv/ssm_conv_f32.loom
inline constexpr const char * ssm_conv_f32_tiled = ggml_hrx_symbol_ssm_conv_f32_tiled;

} // namespace ggml_hrx_kernels

// The target records of each device architecture: @ggml_wave32, @ggml_wave64, @ggml_gfx11 and @ggml_gfx12.
// The names are in ggml_hrx_kernel_targets in kernels/kernels.cmake.
inline constexpr ggml_hrx_loomb_file ggml_hrx_targets[] = {
    { "gfx1100", ggml_hrx_target_gfx1100, sizeof(ggml_hrx_target_gfx1100) },
    { "gfx1101", ggml_hrx_target_gfx1101, sizeof(ggml_hrx_target_gfx1101) },
    { "gfx1102", ggml_hrx_target_gfx1102, sizeof(ggml_hrx_target_gfx1102) },
    { "gfx1103", ggml_hrx_target_gfx1103, sizeof(ggml_hrx_target_gfx1103) },
    { "gfx1150", ggml_hrx_target_gfx1150, sizeof(ggml_hrx_target_gfx1150) },
    { "gfx1151", ggml_hrx_target_gfx1151, sizeof(ggml_hrx_target_gfx1151) },
    { "gfx1152", ggml_hrx_target_gfx1152, sizeof(ggml_hrx_target_gfx1152) },
    { "gfx1200", ggml_hrx_target_gfx1200, sizeof(ggml_hrx_target_gfx1200) },
    { "gfx1201", ggml_hrx_target_gfx1201, sizeof(ggml_hrx_target_gfx1201) },
};

// Returns nullptr if there is no target file for the kernel target.
inline const ggml_hrx_loomb_file * ggml_hrx_find_target(const char * kernel_target) {
    for (const ggml_hrx_loomb_file & target : ggml_hrx_targets) {
        if (std::strcmp(target.name, kernel_target) == 0) {
            return &target;
        }
    }
    return nullptr;
}
