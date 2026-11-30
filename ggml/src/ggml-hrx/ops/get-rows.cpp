#include "ggml-hrx-ops.h"

#include <climits>

// Counts and spans are 32-bit launch scalars.
static bool ggml_hrx_rows_fits(const ggml_tensor * t) {
    return ggml_nelements(t) < INT_MAX && ggml_nbytes(t) / ggml_type_size(t->type) < INT_MAX;
}

static int64_t ggml_hrx_rows_span(const ggml_tensor * t) {
    return (int64_t) (ggml_nbytes(t) / ggml_type_size(t->type));
}

bool ggml_hrx_supports_get_rows(const ggml_hrx_device_context * dev, const ggml_tensor * op) {
    GGML_UNUSED(dev);
    const ggml_tensor * src = op->src[0];
    const ggml_tensor * ids = op->src[1];
    if (src->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(op)) {
        return false;
    }
    int64_t s[GGML_MAX_DIMS];
    return ggml_hrx_elem_strides(src, s) && ggml_hrx_elem_strides(ids, s) && ggml_hrx_rows_fits(src) &&
           ggml_hrx_rows_fits(ids) && ggml_hrx_rows_fits(op);
}

bool ggml_hrx_op_get_rows(ggml_backend_hrx_context * ctx, const ggml_tensor * node) {
    const ggml_tensor * src = node->src[0];
    const ggml_tensor * ids = node->src[1];

    const int64_t n = ggml_nelements(node);
    if (n == 0) {
        return true;
    }

    int64_t is[GGML_MAX_DIMS];
    int64_t ss[GGML_MAX_DIMS];
    ggml_hrx_elem_strides(ids, is);
    ggml_hrx_elem_strides(src, ss);

    // The rows kernels need all indices below 2^31 - 8.
    const bool    rows   = node->ne[0] % 4 == 0 && ss[0] == 1 && n <= INT_MAX - 4096 && ggml_hrx_rows_span(src) <= INT_MAX - 4096;
    const int64_t groups = rows ? ggml_hrx_stream_groups(ctx->device, n) : 0;

    ggml_hrx_kernel_desc desc;
    desc.file = "rows/get_rows_f32.loom";
    desc.config.push_back(ggml_hrx_elementwise_wg_config(ctx->device));
    if (groups > 0) {
        desc.symbol = "ggml_get_rows_f32_stream";
        ggml_hrx_kernel * kernel = ggml_hrx_get_kernel(ctx->device, desc);
        return ggml_hrx_dispatch(ctx, kernel, { groups },
            {
                n, groups, node->ne[0], node->ne[1], node->ne[2],
                src->ne[1], ss[1], ss[2], ss[3], ggml_hrx_rows_span(src),
                is[0], is[1], is[2], ggml_hrx_rows_span(ids),
            },
            { src, ids, node });
    }
    desc.symbol = rows ? "ggml_get_rows_f32_rows" : "ggml_get_rows_f32";
    ggml_hrx_kernel * kernel = ggml_hrx_get_kernel(ctx->device, desc);

    return ggml_hrx_dispatch(ctx, kernel, { n },
        {
            n, node->ne[0], node->ne[1], node->ne[2],
            src->ne[1], ss[0], ss[1], ss[2], ss[3], ggml_hrx_rows_span(src),
            is[0], is[1], is[2], ggml_hrx_rows_span(ids),
        },
        { src, ids, node });
}
