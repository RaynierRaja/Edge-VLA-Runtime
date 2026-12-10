#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "frame_stream.hpp"

namespace edge_vla {

/// Configuration for temporal patch-difference pruning.
struct PatchPrunerConfig {
    std::uint32_t patch_size = 16;
    float diff_threshold = 0.05F;
    std::uint32_t keyframe_interval = 10;
    float ood_spike_ratio = 0.80F;
};

/// Pre-allocated output from a temporal patch-pruning pass.
struct PatchMaskResult {
    std::uint32_t grid_cols = 0;
    std::uint32_t grid_rows = 0;
    std::uint32_t total_patches = 0;
    std::uint32_t active_patches = 0;
    bool is_keyframe = false;
    bool ood_scene_spike = false;
    float pruned_ratio = 0.0F;
    std::vector<std::uint8_t> keep_mask;       // 1 = keep, 0 = pruned.
    std::vector<std::uint32_t> active_indices; // Dense indices of kept patches.
    std::vector<float> patch_l1_scores;        // Per-patch L1 mean diff.
};

/// Backend-agnostic interface for CPU and Apple Metal temporal patch pruners.
class ITokenPruner {
public:
    virtual ~ITokenPruner() = default;

    /// Pre-allocate scratch/GPU buffers for fixed image geometry.
    virtual bool initialize(std::uint32_t width,
                            std::uint32_t height,
                            std::uint32_t channels,
                            const PatchPrunerConfig& config) = 0;

    /// Compute keep/skip mask comparing `current` against `previous` (optional).
    virtual bool compute_mask(const FrameSlot& current,
                              const FrameSlot* previous,
                              PatchMaskResult& out_result) = 0;

    virtual const char* backend_name() const noexcept = 0;
};

/// Deterministic CPU reference implementation for patch-diff pruning.
class CpuTokenPruner final : public ITokenPruner {
public:
    bool initialize(std::uint32_t width,
                    std::uint32_t height,
                    std::uint32_t channels,
                    const PatchPrunerConfig& config) override;

    bool compute_mask(const FrameSlot& current,
                      const FrameSlot* previous,
                      PatchMaskResult& out_result) override;

    const char* backend_name() const noexcept override { return "cpu-reference"; }

private:
    std::uint32_t width_ = 0;
    std::uint32_t height_ = 0;
    std::uint32_t channels_ = 0;
    PatchPrunerConfig config_;
};

/// Factory returning Apple Metal pruner when available, otherwise CPU reference.
std::unique_ptr<ITokenPruner> create_token_pruner(bool prefer_metal = true);

}  // namespace edge_vla
