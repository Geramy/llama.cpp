#include "ggml-hrx-ops.h"

#include <algorithm>
#include <climits>
#include <cstdlib>
#include <string>

// The matrix-op kernel (kernels/matmul/mul_mat_wmma.loom) gets wave32 providers for gfx11 and gfx12 from motifs/wmma.loom.
// Other archs use the tiled kernel without matrix ops until their layout is validated.
static bool ggml_hrx_mul_mat_wmma_arch(const ggml_hrx_device_context * dev) {
    const ggml_hrx_matrix_op op = dev->arch->matrix_op;
    return (op == GGML_HRX_MATRIX_OP_WMMA_GFX11 || op == GGML_HRX_MATRIX_OP_WMMA_GFX12) && dev->arch->wave32;
}

// Weight type config value of kernels/matmul/lib/mm_core.loom. The value is -1 if the type is not supported.
static int ggml_hrx_mul_mat_weight_type(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:    return 0;
        case GGML_TYPE_F16:    return 1;
        case GGML_TYPE_Q4_0:   return 2;
        case GGML_TYPE_BF16:   return 3;
        case GGML_TYPE_Q8_0:   return 4;
        case GGML_TYPE_Q5_K:   return 5;
        case GGML_TYPE_Q6_K:   return 6;
        case GGML_TYPE_Q4_K:   return 7;
        case GGML_TYPE_IQ4_XS: return 8;
        case GGML_TYPE_IQ4_NL: return 9;
        case GGML_TYPE_Q3_K:   return 10;
        case GGML_TYPE_IQ3_S:  return 11;
        default:               return -1;
    }
}

// The blocks of Q4_0, Q8_0, Q6_K, Q3_K and the IQ types have only 2-byte alignment.
static size_t ggml_hrx_mul_mat_weight_unit(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:   return 4;
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ3_S:  return 2;
        default:               return ggml_type_size(type);
    }
}

// F32, F16 and BF16 rows must be contiguous.
static bool ggml_hrx_mul_mat_weight_strides(const ggml_tensor * w, int64_t s[GGML_MAX_DIMS]) {
    const size_t unit = ggml_hrx_mul_mat_weight_unit(w->type);
    if (w->view_offs % unit != 0) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (w->nb[i] % unit != 0) {
            return false;
        }
        s[i] = (int64_t) (w->nb[i] / unit);
    }
    return ggml_is_quantized(w->type) || s[0] == 1;
}

static int64_t ggml_hrx_mul_mat_weight_span(const ggml_tensor * w) {
    return (int64_t) (ggml_nbytes(w) / ggml_hrx_mul_mat_weight_unit(w->type));
}

bool ggml_hrx_supports_mul_mat(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    const ggml_tensor * w = op->src[0];
    const ggml_tensor * x = op->src[1];
    if (ggml_hrx_mul_mat_weight_type(w->type) < 0 || x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    // Weight and activation scales are not supported.
    if (op->src[2] != nullptr || op->src[3] != nullptr) {
        return false;
    }
    // graph_compute skips an empty dst (for example no output rows).
    if (ggml_is_empty(op)) {
        return true;
    }
    int64_t s[GGML_MAX_DIMS];
    if (!ggml_hrx_mul_mat_weight_strides(w, s) || !ggml_hrx_elem_strides(x, s) || !ggml_hrx_elem_strides(op, s)) {
        return false;
    }
    if (x->view_offs % sizeof(float) != 0 || op->nb[0] != sizeof(float)) {
        return false;
    }
    // An empty tensor cannot be a buffer binding.
    if (ggml_is_empty(w) || ggml_is_empty(x)) {
        return false;
    }
    // The tiled kernels use one workgroup in y for each 32 rows or columns.
    const int64_t max_yz = dev->arch->max_workgroups_yz;
    if ((w->ne[1] + 31) / 32 > max_yz || (x->ne[1] + 31) / 32 > max_yz || x->ne[2] * x->ne[3] > max_yz) {
        return false;
    }
    // Indices, strides and spans are 32-bit launch scalars.
    return ggml_nbytes(w) <= INT_MAX && ggml_nbytes(x) <= INT_MAX && ggml_nbytes(op) <= INT_MAX;
}

// The integer dot kernels for 2 to 8 columns (matmul/mul_mat_xk8.loom).
static const char * ggml_hrx_mul_mat_xk8_symbol(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_K:   return "ggml_mul_mat_xk8_q4_k";
        case GGML_TYPE_Q5_K:   return "ggml_mul_mat_xk8_q5_k";
        case GGML_TYPE_Q6_K:   return "ggml_mul_mat_xk8_q6_k";
        case GGML_TYPE_Q8_0:   return "ggml_mul_mat_xk8_q8_0";
        case GGML_TYPE_IQ4_XS: return "ggml_mul_mat_xk8_iq4_xs";
        case GGML_TYPE_IQ4_NL: return "ggml_mul_mat_xk8_iq4_nl";
        case GGML_TYPE_Q3_K:   return "ggml_mul_mat_xk8_q3_k";
        default:               return nullptr;
    }
}

// The matrix-op kernel needs K in steps of 32 and contiguous input rows.
// It converts src1 to F16. The src1 precision request must allow this.
static bool ggml_hrx_mul_mat_use_wmma(const ggml_tensor * node, const ggml_tensor * w, const int64_t xs[GGML_MAX_DIMS]) {
    const ggml_prec prec_src1 = ggml_prec_get_src(node, 1);
    if (prec_src1 != GGML_PREC_UNDEFINED && prec_src1 < GGML_PREC_F16) {
        return false;
    }
    switch (w->type) {
        case GGML_TYPE_F16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ3_S:
            break;
        default:
            return false;
    }
    return w->ne[0] % 32 == 0 && xs[0] == 1;
}

// The matrix-op kernels exist in the F16 format for all types. The I8 kernel exists for Q4_K on gfx12 with K a multiple of 256.
static bool ggml_hrx_mul_mat_format_has_kernel(const ggml_hrx_device_context * dev, ggml_hrx_matrix_format format, const ggml_tensor * w) {
    if (format == GGML_HRX_MATRIX_FORMAT_F16) {
        return true;
    }
    if (dev->arch->matrix_op != GGML_HRX_MATRIX_OP_WMMA_GFX12) {
        return false;
    }
    if (format == GGML_HRX_MATRIX_FORMAT_FP8) {
        return w->ne[0] % 64 == 0;
    }
    return format == GGML_HRX_MATRIX_FORMAT_I8 && w->type == GGML_TYPE_Q4_K && w->ne[0] % 256 == 0;
}

static ggml_hrx_matrix_format ggml_hrx_mul_mat_wmma_format(const ggml_hrx_device_context * dev, const ggml_tensor * w) {
    const ggml_hrx_matrix_format format = dev->tune->mul_mat_precision.prefill_format[w->type];
    return ggml_hrx_mul_mat_format_has_kernel(dev, format, w) ? format : GGML_HRX_MATRIX_FORMAT_F16;
}

bool ggml_hrx_op_mul_mat(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    const ggml_tensor * w = node->src[0];
    const ggml_tensor * x = node->src[1];

    int64_t ws[GGML_MAX_DIMS];
    int64_t xs[GGML_MAX_DIMS];
    int64_t ds[GGML_MAX_DIMS];
    ggml_hrx_mul_mat_weight_strides(w, ws);
    ggml_hrx_elem_strides(x, xs);
    ggml_hrx_elem_strides(node, ds);

    ggml_hrx_mul_mat_vec_tune mv = ctx->device->tune->mul_mat_vec[w->type];
    // The vector kernels read K in 256-value superblocks with 4-wide activation loads.
    // The choice does not depend on the column count. Thus a column gets the same result for each batch size.
    const bool k_tail = w->ne[0] % 256 != 0;
    // The vec_xs kernel reads a partial last superblock only for quantized weights. IQ4_NL does not build with it.
    const bool vec_xs = x->ne[1] <= mv.max_cols && w->ne[0] <= mv.xs_max_k && xs[0] == 1 &&
                        (!k_tail || (ggml_is_quantized(w->type) && w->type != GGML_TYPE_IQ4_NL));
    const bool vec    = !vec_xs && x->ne[1] <= mv.max_cols && !k_tail && xs[0] == 1;
    const bool wmma   = x->ne[1] > mv.max_cols && ggml_hrx_mul_mat_wmma_arch(ctx->device) &&
                        ggml_hrx_mul_mat_use_wmma(node, w, xs);

    const int64_t n_batch = x->ne[2] * x->ne[3];

    // Q4_K with 3 to 8 columns: the activations go to int8 blocks and the kernel uses integer dot products.
    if (ggml_hrx_mul_mat_xk8_symbol(w->type) != nullptr && ctx->device->tune->mul_mat_precision.act_int8_xk && x->ne[1] >= ctx->device->tune->mul_mat_xk.int8_min_cols &&
        x->ne[1] <= 8 && x->ne[1] <= mv.max_cols && xs[0] == 1 && !k_tail) {
        const int64_t n_sb = w->ne[0] / 256;
        int64_t       slots = 0;
        for (int64_t s = std::min<int64_t>(n_sb, ctx->device->tune->mul_mat_xk.int8_slots); s >= 4; --s) {
            if (n_sb % s == 0) {
                slots = s;
                break;
            }
        }
        const int64_t rows_q = x->ne[1] * n_batch;
        const int64_t nb     = w->ne[0] / 32;
        const int64_t rows   = std::min<int64_t>(ctx->device->tune->mul_mat_xk.int8_rows, 12288 / (x->ne[1] * n_sb));
        if (slots > 0 && rows >= 1 && rows_q * w->ne[0] + 8 * rows_q * nb < INT_MAX) {
            const ggml_tensor * q8 = ggml_hrx_scratch(ctx, (size_t) (rows_q * w->ne[0] + 8 * rows_q * nb));
            if (q8 == nullptr) {
                return false;
            }
            ggml_hrx_kernel_desc qdesc;
            qdesc.file   = "matmul/q8_act.loom";
            qdesc.symbol = "ggml_q8_act_quantize";
            qdesc.config.push_back(ggml_hrx_elementwise_wg_config(ctx->device));
            ggml_hrx_kernel * qkernel = ggml_hrx_get_kernel(ctx->device, qdesc);
            const int64_t     n_thr   = rows_q * nb * 4;
            if (!ggml_hrx_dispatch(ctx, qkernel, { n_thr },
                    { n_thr, w->ne[0], x->ne[1], x->ne[2], xs[1], xs[2], xs[3], (int64_t) (ggml_nbytes(x) / sizeof(float)), rows_q },
                    { x, q8 })) {
                return false;
            }
            ggml_hrx_kernel_desc xdesc;
            xdesc.file   = "matmul/mul_mat_xk8.loom";
            xdesc.symbol = ggml_hrx_mul_mat_xk8_symbol(w->type);
            xdesc.libs   = { "motifs/common.loom", "motifs/float.loom", "motifs/iq3_s.loom", "motifs/iq4.loom", "motifs/kq.loom",
                             "motifs/q3_k.loom", "motifs/q4_0.loom", "motifs/q6_k.loom", "motifs/q8_0.loom",
                             "matmul/lib/mm_core.loom", "matmul/lib/mm_vec.loom" };
            xdesc.config = {
                { "ggml.mul_mat.xk_cols", std::to_string(x->ne[1]) },
                { "ggml.mul_mat.xk_slots", std::to_string(slots) },
                { "ggml.mul_mat.xk_chunks", std::to_string(n_sb / slots) },
                { "ggml.mul_mat.xk_rows", std::to_string(rows) },
                { "ggml.mul_mat.xk_depth", std::to_string(ctx->device->tune->mul_mat_xk.depth) },
                { "ggml.mul_mat.xk_stage", std::to_string(rows * x->ne[1] * n_sb) },
            };
            ggml_hrx_kernel * xkernel = ggml_hrx_get_kernel(ctx->device, xdesc);
            return ggml_hrx_dispatch(ctx, xkernel, { w->ne[1], n_batch },
                {
                    w->ne[0], w->ne[1], x->ne[1], x->ne[2], x->ne[2] / w->ne[2], x->ne[3] / w->ne[3],
                    ws[1], ws[2], ws[3], ggml_hrx_mul_mat_weight_span(w),
                    0, 0, 0, 0, rows_q,
                    ds[1], ds[2], ds[3], (int64_t) (ggml_nbytes(node) / sizeof(float)),
                },
                { w, q8, node });
        }
    }

    // For 2 to 8 columns the xk kernel keeps the activations of a K chunk in registers.
    // K is split into Q chunks of S superblocks. A workgroup has 16 lanes for each superblock of a chunk.
    const ggml_hrx_mul_mat_xk_tune & xk = ctx->device->tune->mul_mat_xk;
    if (x->ne[1] >= 2 && x->ne[1] <= 8 && x->ne[1] <= mv.max_cols && xs[0] == 1 && !k_tail) {
        const int64_t n_sb = w->ne[0] / 256;
        int64_t       slots = 0;
        for (int64_t s = std::min(n_sb, xk.max_slots); s >= 4; --s) {
            if (n_sb % s == 0) {
                slots = s;
                break;
            }
        }
        if (slots > 0) {
            const int64_t chunks = n_sb / slots;
            // The stage holds one value for each row, column and superblock.
            const int64_t rows = std::min<int64_t>(xk.rows, 12288 / (x->ne[1] * n_sb));
            if (rows >= 1) {
                ggml_hrx_kernel_desc xdesc;
                xdesc.file   = "matmul/mul_mat_xk.loom";
                xdesc.symbol = "ggml_mul_mat_xk";
                xdesc.libs   = { "motifs/common.loom", "motifs/float.loom", "motifs/iq3_s.loom", "motifs/iq4.loom", "motifs/kq.loom",
                                 "motifs/q3_k.loom", "motifs/q4_0.loom", "motifs/q6_k.loom", "motifs/q8_0.loom",
                                 "matmul/lib/mm_core.loom", "matmul/lib/mm_vec.loom" };
                xdesc.config = {
                    { "ggml.mul_mat.weight_type", std::to_string(ggml_hrx_mul_mat_weight_type(w->type)) },
                    { "ggml.mul_mat.xk_cols", std::to_string(x->ne[1]) },
                    { "ggml.mul_mat.xk_slots", std::to_string(slots) },
                    { "ggml.mul_mat.xk_chunks", std::to_string(chunks) },
                    { "ggml.mul_mat.xk_rows", std::to_string(rows) },
                    { "ggml.mul_mat.xk_stage", std::to_string(rows * x->ne[1] * n_sb) },
                    { "ggml.mul_mat.xk_depth", std::to_string(xk.depth) },
                };
                ggml_hrx_kernel * xkernel = ggml_hrx_get_kernel(ctx->device, xdesc);
                return ggml_hrx_dispatch(ctx, xkernel, { w->ne[1], n_batch },
                    {
                        w->ne[0], w->ne[1], x->ne[1], x->ne[2], x->ne[2] / w->ne[2], x->ne[3] / w->ne[3],
                        ws[1], ws[2], ws[3], ggml_hrx_mul_mat_weight_span(w),
                        xs[0], xs[1], xs[2], xs[3], (int64_t) (ggml_nbytes(x) / sizeof(float)),
                        ds[1], ds[2], ds[3], (int64_t) (ggml_nbytes(node) / sizeof(float)),
                    },
                    { w, x, node });
            }
        }
    }


    // The FP8 and I8 kernels use the 128 x 256 tile. A matmul that leaves compute units idle uses the F16 kernels.
    const int64_t tiles_256 = ((w->ne[1] + 127) / 128) * ((x->ne[1] + 255) / 256) * n_batch;
    // The FP8 kernel reads the input as FP8 with one scale for each row (x_f8.loom).
    if (wmma && x->ne[1] >= 64 && tiles_256 >= ctx->device->n_cu && ggml_hrx_mul_mat_wmma_format(ctx->device, w) == GGML_HRX_MATRIX_FORMAT_FP8) {
        const int64_t k      = w->ne[0];
        const int64_t rows_q = x->ne[1] * n_batch;
        const size_t  bytes  = (size_t) (rows_q * k + rows_q * 4);
        if (rows_q * k >= INT_MAX / 2 || bytes >= (size_t) INT_MAX) {
            return false;
        }
        const ggml_tensor * q8 = ggml_hrx_scratch(ctx, bytes);
        if (q8 == nullptr) {
            return false;
        }
        ggml_hrx_kernel_desc qdesc;
        qdesc.file   = "matmul/x_f8.loom";
        qdesc.symbol = "ggml_x_f8_quantize";
        ggml_hrx_kernel * qkernel = ggml_hrx_get_kernel(ctx->device, qdesc);
        if (!ggml_hrx_dispatch(ctx, qkernel, { rows_q },
                { rows_q, k, x->ne[1], x->ne[2], xs[1], xs[2], xs[3], (int64_t) (ggml_nbytes(x) / sizeof(float)) },
                { x, q8 })) {
            return false;
        }
        ggml_hrx_kernel_desc fdesc;
        fdesc.file   = "matmul/mul_mat_wmma_f8.loom";
        fdesc.symbol = "ggml_mul_mat_wmma_f8";
        fdesc.libs   = { "motifs/common.loom", "motifs/float.loom", "motifs/iq3_s.loom", "motifs/iq4.loom", "motifs/kq.loom", "motifs/q3_k.loom",
                         "motifs/q4_0.loom", "motifs/q6_k.loom", "motifs/q8_0.loom", "matmul/lib/mm_core.loom", "matmul/lib/mm_vec.loom",
                         "matmul/lib/mm_wmma.loom", "motifs/wmma.loom" };
        fdesc.config = { { "ggml.mul_mat.weight_type", std::to_string(ggml_hrx_mul_mat_weight_type(w->type)) } };
        ggml_hrx_kernel * fkernel = ggml_hrx_get_kernel(ctx->device, fdesc);
        return ggml_hrx_dispatch(ctx, fkernel, { w->ne[1], x->ne[1], n_batch },
            {
                k, w->ne[1], x->ne[1], x->ne[2], x->ne[2] / w->ne[2], x->ne[3] / w->ne[3],
                ws[1], ws[2], ws[3], ggml_hrx_mul_mat_weight_span(w),
                1, k, x->ne[1] * k, x->ne[1] * k * x->ne[2], rows_q * k,
                ds[1], ds[2], ds[3], (int64_t) (ggml_nbytes(node) / sizeof(float)),
            },
            { w, q8, node });
    }

    // The integer kernel reads the input as int8 blocks of 256 values (x_q8k.loom).
    if (wmma && x->ne[1] >= 64 && tiles_256 >= ctx->device->n_cu && ggml_hrx_mul_mat_wmma_format(ctx->device, w) == GGML_HRX_MATRIX_FORMAT_I8) {
        const int64_t k      = w->ne[0];
        const int64_t rows_q = x->ne[1] * n_batch;
        const size_t  bytes  = (size_t) (rows_q * k + rows_q * (k / 256) * 4 + rows_q * (k / 32) * 2);
        if (rows_q * k >= INT_MAX / 2 || bytes >= (size_t) INT_MAX) {
            return false;
        }
        const ggml_tensor * q8 = ggml_hrx_scratch(ctx, bytes);
        if (q8 == nullptr) {
            return false;
        }
        ggml_hrx_kernel_desc qdesc;
        qdesc.file   = "matmul/x_q8k.loom";
        qdesc.symbol = "ggml_x_q8k_quantize";
        qdesc.config.push_back(ggml_hrx_elementwise_wg_config(ctx->device));
        ggml_hrx_kernel * qkernel = ggml_hrx_get_kernel(ctx->device, qdesc);
        const int64_t     n_thr   = rows_q * k / 8;
        if (!ggml_hrx_dispatch(ctx, qkernel, { n_thr },
                { n_thr, k, x->ne[1], x->ne[2], xs[1], xs[2], xs[3], (int64_t) (ggml_nbytes(x) / sizeof(float)), rows_q },
                { x, q8 })) {
            return false;
        }
        ggml_hrx_kernel_desc idesc;
        idesc.file   = "matmul/mul_mat_i8.loom";
        idesc.symbol = "ggml_mul_mat_i8_q4_k";
        idesc.libs   = { "motifs/common.loom", "motifs/float.loom", "motifs/iq3_s.loom", "motifs/iq4.loom", "motifs/kq.loom", "motifs/q3_k.loom",
                         "motifs/q4_0.loom", "motifs/q6_k.loom", "motifs/q8_0.loom", "matmul/lib/mm_core.loom", "matmul/lib/mm_vec.loom",
                         "matmul/lib/mm_wmma.loom", "motifs/wmma.loom" };
        idesc.config = { { "ggml.mul_mat.weight_type", std::to_string(ggml_hrx_mul_mat_weight_type(w->type)) } };
        ggml_hrx_kernel * ikernel = ggml_hrx_get_kernel(ctx->device, idesc);
        return ggml_hrx_dispatch(ctx, ikernel, { w->ne[1], x->ne[1], n_batch },
            {
                k, w->ne[1], x->ne[1], x->ne[2], x->ne[2] / w->ne[2], x->ne[3] / w->ne[3],
                ws[1], ws[2], ws[3], ggml_hrx_mul_mat_weight_span(w),
                1, k, x->ne[1] * k, x->ne[1] * k * x->ne[2], rows_q * k,
                ds[1], ds[2], ds[3], (int64_t) (ggml_nbytes(node) / sizeof(float)),
            },
            { w, q8, node });
    }

    // The matrix-op kernels read the input as F16. One pass rounds it for all row tiles.
    const ggml_tensor * x_bind = x;
    int64_t             x_s[GGML_MAX_DIMS] = { xs[0], xs[1], xs[2], xs[3] };
    int64_t             x_span             = (int64_t) (ggml_nbytes(x) / sizeof(float));
    if (wmma) {
        const int64_t k    = w->ne[0];
        const int64_t rows = x->ne[1] * n_batch;
        const ggml_tensor * x16 = ggml_hrx_scratch(ctx, (size_t) (rows * k * sizeof(ggml_fp16_t)));
        if (x16 == nullptr) {
            return false;
        }
        ggml_hrx_kernel_desc cdesc;
        cdesc.file   = "matmul/x_f16.loom";
        cdesc.symbol = "ggml_mul_mat_x_f16";
        cdesc.config.push_back(ggml_hrx_elementwise_wg_config(ctx->device));
        ggml_hrx_kernel * ckernel = ggml_hrx_get_kernel(ctx->device, cdesc);
        const int64_t     chunks  = k / 8;
        if (!ggml_hrx_dispatch(ctx, ckernel, { rows * chunks },
                { rows * chunks, chunks, x->ne[1], x->ne[2], xs[1], xs[2], xs[3], x_span }, { x, x16 })) {
            return false;
        }
        x_bind = x16;
        x_s[0] = 1;
        x_s[1] = k;
        x_s[2] = x->ne[1] * k;
        x_s[3] = x->ne[1] * k * x->ne[2];
        x_span = rows * k;
    }
    ggml_hrx_kernel_desc desc;
    const int64_t wide_min = ctx->device->tune->mul_mat_wmma_wide_min_cols;
    // A tile that leaves compute units without a workgroup is replaced by a narrower tile.
    const int64_t row_tiles = (w->ne[1] + 127) / 128;
    const int64_t n_cu      = ctx->device->n_cu;
    const bool    wide     = wmma && x->ne[1] >= wide_min && row_tiles * ((x->ne[1] + 127) / 128) * n_batch >= n_cu;
    desc.file   = wmma ? "matmul/mul_mat_wmma.loom" : "matmul/mul_mat.loom";
    const bool c256 = wide && ctx->device->tune->mul_mat_wmma_c256 != 0 && x->ne[1] >= 256 &&
                      row_tiles * ((x->ne[1] + 255) / 256) * n_batch >= n_cu;
    // The decode kernels read one input column.
    const bool sk = vec && x->ne[1] == 1 && w->ne[1] <= mv.split_rows;
    const bool mr = vec && !sk && x->ne[1] == 1 && mv.rows_per_wave > 1;
    // IQ4_XS has an integer dot template too (ggml_iq4_xs_dotq16). It was not faster in llama-bench and is not used.
    const bool q8 = mr && ctx->device->tune->mul_mat_precision.act_int8_vec &&
                    (w->type == GGML_TYPE_Q4_K || w->type == GGML_TYPE_Q5_K) && w->ne[0] % 512 == 0;
    desc.symbol = c256 ? "ggml_mul_mat_wmma256c" : wide ? "ggml_mul_mat_wmma128" : wmma ? "ggml_mul_mat_wmma" : vec_xs ? "ggml_mul_mat_vec_xs" : sk ? "ggml_mul_mat_vec_sk" : mr ? "ggml_mul_mat_vec_mr" : vec ? "ggml_mul_mat_vec" : "ggml_mul_mat_tiled";
    desc.libs   = { "motifs/common.loom", "motifs/float.loom", "motifs/iq3_s.loom", "motifs/iq4.loom", "motifs/kq.loom", "motifs/q3_k.loom",
                    "motifs/q4_0.loom", "motifs/q6_k.loom", "motifs/q8_0.loom", "matmul/lib/mm_core.loom", "matmul/lib/mm_vec.loom" };
    if (wmma) {
        desc.libs.push_back("matmul/lib/mm_wmma.loom");
        desc.libs.push_back("motifs/wmma.loom");
    }
    desc.config = { { "ggml.mul_mat.weight_type", std::to_string(ggml_hrx_mul_mat_weight_type(w->type)) } };
    if (vec_xs || vec) {
        desc.config.push_back({ "ggml.mul_mat.vec_cols", std::to_string(x->ne[1]) });
    }
    if (vec_xs) {
        desc.config.push_back({ "ggml.mul_mat.vec_xs_workgroups", std::to_string(mv.xs_wg_per_cu * ctx->device->n_cu) });
        desc.config.push_back({ "ggml.mul_mat.vec_xs_depth", std::to_string(mv.xs_depth) });
        desc.config.push_back({ "ggml.mul_mat.vec_k_tail", k_tail ? "1" : "0" });
    } else if (vec) {
        desc.config.push_back({ "ggml.mul_mat.vec_rows", std::to_string(mv.rows) });
        desc.config.push_back({ "ggml.mul_mat.vec_read_ahead_cols", std::to_string(mv.read_ahead_cols) });
        desc.config.push_back({ "ggml.mul_mat.vec_depth", std::to_string(mv.vec_depth) });
        if (sk || mr) {
            desc.config.push_back({ "ggml.mul_mat.vec_sb_even", w->ne[0] % 512 == 0 ? "1" : "0" });
        }
        if (sk) {
            desc.config.push_back({ "ggml.mul_mat.vec_splitk", std::to_string(mv.split_k) });
        }
        if (mr) {
            desc.config.push_back({ "ggml.mul_mat.vec_rpw", std::to_string(mv.rows_per_wave) });
        }
    }
    int64_t x_span_arg = x_span;
    if (q8) {
        const int64_t k      = w->ne[0];
        const int64_t nb     = k / 32;
        const int64_t rows_q = n_batch;
        const uint64_t      uses0 = ctx->scratch_uses;
        const ggml_tensor * xq    = ggml_hrx_scratch(ctx, (size_t) (rows_q * k + 8 * rows_q * nb));
        if (xq == nullptr) {
            return false;
        }
        const bool reuse = ctx->q8_valid && ctx->q8_src == x->data && ctx->q8_data == xq->data && ctx->q8_k == k &&
                           ctx->q8_rows == rows_q && ctx->q8_epoch == uses0;
        if (!reuse) {
            ggml_hrx_kernel_desc qdesc;
            qdesc.file   = "matmul/q8_act.loom";
            qdesc.symbol = "ggml_q8_act_quantize";
            qdesc.config.push_back(ggml_hrx_elementwise_wg_config(ctx->device));
            ggml_hrx_kernel * qkernel = ggml_hrx_get_kernel(ctx->device, qdesc);
            const int64_t     n_thr   = rows_q * nb * 4;
            if (!ggml_hrx_dispatch(ctx, qkernel, { n_thr },
                    { n_thr, k, x->ne[1], x->ne[2], xs[1], xs[2], xs[3], (int64_t) (ggml_nbytes(x) / sizeof(float)), rows_q },
                    { x, xq })) {
                return false;
            }
        }
        ctx->q8_valid = true;
        ctx->q8_src   = x->data;
        ctx->q8_data  = xq->data;
        ctx->q8_k     = k;
        ctx->q8_rows  = rows_q;
        ctx->q8_epoch = ctx->scratch_uses;
        x_bind     = xq;
        x_span_arg = rows_q;
        desc.file   = "matmul/mul_mat_q8.loom";
        desc.symbol = "ggml_mul_mat_vec_mq";
        desc.config = { { "ggml.mul_mat.weight_type", std::to_string(ggml_hrx_mul_mat_weight_type(w->type)) },
                        { "ggml.mul_mat.vec_rows", std::to_string(mv.rows) },
                        { "ggml.mul_mat.vec_rpw", std::to_string(mv.rows_per_wave) },
                        { "ggml.mul_mat.vec_depth", std::to_string(mv.vec_depth) },
                        { "ggml.mul_mat.vec_sb_even", "1" } };
    }
    ggml_hrx_kernel * kernel = ggml_hrx_get_kernel(ctx->device, desc);

    std::vector<int64_t> workload;
    if (vec_xs) {
        workload = { w->ne[1], w->ne[0], n_batch };
    } else if (vec) {
        workload = { w->ne[1], n_batch };
    } else {
        workload = { w->ne[1], x->ne[1], n_batch };
    }

    return ggml_hrx_dispatch(ctx, kernel, workload,
        {
            w->ne[0], w->ne[1], x->ne[1], x->ne[2], x->ne[2] / w->ne[2], x->ne[3] / w->ne[3],
            ws[1], ws[2], ws[3], ggml_hrx_mul_mat_weight_span(w),
            x_s[0], x_s[1], x_s[2], x_s[3], x_span_arg,
            ds[1], ds[2], ds[3], (int64_t) (ggml_nbytes(node) / sizeof(float)),
        },
        { w, x_bind, node });
}
