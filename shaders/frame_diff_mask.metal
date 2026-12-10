#include <metal_stdlib>
using namespace metal;

struct DiffParams {
    uint width;
    uint height;
    uint channels;
    uint patch_size;
    uint grid_cols;
    float diff_threshold;
};

/// Computes mean L1 pixel difference per (patch_size x patch_size) block
/// between current and previous normalized RGB frames, emitting keep_mask (0/1).
kernel void frame_diff_mask(
    device const float* current_frame [[buffer(0)]],
    device const float* previous_frame [[buffer(1)]],
    device uchar* keep_mask [[buffer(2)]],
    device float* patch_l1_scores [[buffer(3)]],
    constant DiffParams& params [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]) {

    if (gid.x >= params.grid_cols) {
        return;
    }
    const uint grid_rows = (params.height + params.patch_size - 1u) / params.patch_size;
    if (gid.y >= grid_rows) {
        return;
    }

    const uint x_start = gid.x * params.patch_size;
    const uint y_start = gid.y * params.patch_size;
    const uint x_end = min(x_start + params.patch_size, params.width);
    const uint y_end = min(y_start + params.patch_size, params.height);

    float sum_l1 = 0.0f;
    uint elems = 0u;

    for (uint y = y_start; y < y_end; ++y) {
        for (uint x = x_start; x < x_end; ++x) {
            const uint base = (y * params.width + x) * params.channels;
            for (uint c = 0u; c < params.channels; ++c) {
                sum_l1 += fabs(current_frame[base + c] - previous_frame[base + c]);
                ++elems;
            }
        }
    }

    const float mean_l1 = (elems > 0u) ? (sum_l1 / float(elems)) : 0.0f;
    const uint patch_idx = gid.y * params.grid_cols + gid.x;
    patch_l1_scores[patch_idx] = mean_l1;
    keep_mask[patch_idx] = (mean_l1 >= params.diff_threshold) ? uchar(1) : uchar(0);
}
