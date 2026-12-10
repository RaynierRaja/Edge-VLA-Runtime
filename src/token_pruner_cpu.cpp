#include "token_pruner.hpp"

#include <algorithm>
#include <cmath>

namespace edge_vla {

bool CpuTokenPruner::initialize(std::uint32_t width,
                                std::uint32_t height,
                                std::uint32_t channels,
                                const PatchPrunerConfig& config) {
    if (width == 0 || height == 0 || channels == 0 || config.patch_size == 0) {
        return false;
    }
    width_ = width;
    height_ = height;
    channels_ = channels;
    config_ = config;
    return true;
}

bool CpuTokenPruner::compute_mask(const FrameSlot& current,
                                  const FrameSlot* previous,
                                  PatchMaskResult& out_result) {
    if (current.width != width_ || current.height != height_ ||
        current.channels != channels_) {
        return false;
    }

    const std::uint32_t ps = config_.patch_size;
    const std::uint32_t cols = (width_ + ps - 1U) / ps;
    const std::uint32_t rows = (height_ + ps - 1U) / ps;
    const std::uint32_t total = cols * rows;

    out_result.grid_cols = cols;
    out_result.grid_rows = rows;
    out_result.total_patches = total;
    out_result.keep_mask.assign(total, 0U);
    out_result.patch_l1_scores.assign(total, 0.0F);
    out_result.active_indices.clear();
    out_result.active_indices.reserve(total);

    const bool force_keyframe =
        (previous == nullptr) ||
        (config_.keyframe_interval > 0 &&
         (current.frame_index % config_.keyframe_interval) == 0);
    out_result.is_keyframe = force_keyframe;

    if (force_keyframe) {
        for (std::uint32_t idx = 0; idx < total; ++idx) {
            out_result.keep_mask[idx] = 1U;
            out_result.patch_l1_scores[idx] = 1.0F;
            out_result.active_indices.push_back(idx);
        }
        out_result.active_patches = total;
        out_result.pruned_ratio = 0.0F;
        out_result.ood_scene_spike = false;
        return true;
    }

    std::uint32_t kept = 0;
    for (std::uint32_t py = 0; py < rows; ++py) {
        const std::uint32_t y_start = py * ps;
        const std::uint32_t y_end = std::min(y_start + ps, height_);
        for (std::uint32_t px = 0; px < cols; ++px) {
            const std::uint32_t x_start = px * ps;
            const std::uint32_t x_end = std::min(x_start + ps, width_);

            double sum_l1 = 0.0;
            std::size_t elems = 0;
            for (std::uint32_t y = y_start; y < y_end; ++y) {
                for (std::uint32_t x = x_start; x < x_end; ++x) {
                    const std::size_t base =
                        (static_cast<std::size_t>(y) * width_ + x) * channels_;
                    for (std::uint32_t c = 0; c < channels_; ++c) {
                        sum_l1 += std::fabs(
                            static_cast<double>(current.pixels[base + c]) -
                            static_cast<double>(previous->pixels[base + c]));
                        ++elems;
                    }
                }
            }

            const float mean_l1 =
                (elems > 0) ? static_cast<float>(sum_l1 / static_cast<double>(elems))
                            : 0.0F;
            const std::uint32_t patch_idx = py * cols + px;
            out_result.patch_l1_scores[patch_idx] = mean_l1;

            if (mean_l1 >= config_.diff_threshold) {
                out_result.keep_mask[patch_idx] = 1U;
                out_result.active_indices.push_back(patch_idx);
                ++kept;
            }
        }
    }

    out_result.active_patches = kept;
    const float active_ratio =
        (total > 0) ? (static_cast<float>(kept) / static_cast<float>(total)) : 0.0F;
    out_result.pruned_ratio = 1.0F - active_ratio;
    out_result.ood_scene_spike = (active_ratio >= config_.ood_spike_ratio);
    return true;
}

#if !defined(__APPLE__) || !defined(EDGE_VLA_ENABLE_METAL)
std::unique_ptr<ITokenPruner> create_token_pruner(bool /*prefer_metal*/) {
    return std::make_unique<CpuTokenPruner>();
}
#endif

}  // namespace edge_vla
