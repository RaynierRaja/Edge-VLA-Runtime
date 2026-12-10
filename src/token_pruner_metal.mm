#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "token_pruner.hpp"

#include <cstring>
#include <memory>

namespace edge_vla {

#if defined(__APPLE__) && defined(EDGE_VLA_ENABLE_METAL)

namespace {

struct MetalDiffParams {
    std::uint32_t width;
    std::uint32_t height;
    std::uint32_t channels;
    std::uint32_t patch_size;
    std::uint32_t grid_cols;
    float diff_threshold;
};

}  // namespace

/// Apple Metal GPU patch-difference pruner using unified shared buffers.
class MetalTokenPruner final : public ITokenPruner {
public:
    ~MetalTokenPruner() override = default;

    bool initialize(std::uint32_t width,
                    std::uint32_t height,
                    std::uint32_t channels,
                    const PatchPrunerConfig& config) override {
        if (width == 0 || height == 0 || channels == 0 || config.patch_size == 0) {
            return false;
        }
        width_ = width;
        height_ = height;
        channels_ = channels;
        config_ = config;

        device_ = MTLCreateSystemDefaultDevice();
        if (device_ == nil) {
            return false;
        }
        queue_ = [device_ newCommandQueue];
        if (queue_ == nil) {
            return false;
        }

        NSError* error = nil;
        NSString* metallib_path = @"frame_diff_mask.metallib";
        id<MTLLibrary> library = nil;
        if ([[NSFileManager defaultManager] fileExistsAtPath:metallib_path]) {
            library = [device_ newLibraryWithURL:[NSURL fileURLWithPath:metallib_path]
                                           error:&error];
        }
        if (library == nil) {
            NSString* source_path = @"shaders/frame_diff_mask.metal";
            if (![[NSFileManager defaultManager] fileExistsAtPath:source_path]) {
                source_path = @"../shaders/frame_diff_mask.metal";
            }
            NSString* shader_src = nil;
            if ([[NSFileManager defaultManager] fileExistsAtPath:source_path]) {
                shader_src = [NSString stringWithContentsOfFile:source_path
                                                       encoding:NSUTF8StringEncoding
                                                          error:&error];
            }
            if (shader_src == nil) {
                static const char* kFallbackMetalShader = R"(
                    #include <metal_stdlib>
                    using namespace metal;
                    struct DiffParams {
                        uint width; uint height; uint channels;
                        uint patch_size; uint grid_cols; float diff_threshold;
                    };
                    kernel void frame_diff_mask(
                        device const float* current_frame [[buffer(0)]],
                        device const float* previous_frame [[buffer(1)]],
                        device uchar* keep_mask [[buffer(2)]],
                        device float* patch_l1_scores [[buffer(3)]],
                        constant DiffParams& params [[buffer(4)]],
                        uint2 gid [[thread_position_in_grid]]) {
                        if (gid.x >= params.grid_cols) return;
                        const uint grid_rows = (params.height + params.patch_size - 1u) / params.patch_size;
                        if (gid.y >= grid_rows) return;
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
                )";
                shader_src = [NSString stringWithUTF8String:kFallbackMetalShader];
            }
            library = [device_ newLibraryWithSource:shader_src options:nil error:&error];
        }
        if (library == nil) {
            return false;
        }

        id<MTLFunction> fn = [library newFunctionWithName:@"frame_diff_mask"];
        if (fn == nil) {
            return false;
        }
        pipeline_ = [device_ newComputePipelineStateWithFunction:fn error:&error];
        if (pipeline_ == nil) {
            return false;
        }

        const std::size_t frame_bytes =
            static_cast<std::size_t>(width_) * height_ * channels_ * sizeof(float);
        const std::uint32_t cols = (width_ + config_.patch_size - 1U) / config_.patch_size;
        const std::uint32_t rows = (height_ + config_.patch_size - 1U) / config_.patch_size;
        const std::size_t total_patches = static_cast<std::size_t>(cols) * rows;

        buf_current_ = [device_ newBufferWithLength:frame_bytes
                                            options:MTLResourceStorageModeShared];
        buf_previous_ = [device_ newBufferWithLength:frame_bytes
                                             options:MTLResourceStorageModeShared];
        buf_mask_ = [device_ newBufferWithLength:total_patches * sizeof(std::uint8_t)
                                         options:MTLResourceStorageModeShared];
        buf_scores_ = [device_ newBufferWithLength:total_patches * sizeof(float)
                                           options:MTLResourceStorageModeShared];

        return buf_current_ != nil && buf_previous_ != nil &&
               buf_mask_ != nil && buf_scores_ != nil;
    }

    bool compute_mask(const FrameSlot& current,
                      const FrameSlot* previous,
                      PatchMaskResult& out_result) override {
        const std::uint32_t cols = (width_ + config_.patch_size - 1U) / config_.patch_size;
        const std::uint32_t rows = (height_ + config_.patch_size - 1U) / config_.patch_size;
        const std::uint32_t total = cols * rows;

        out_result.grid_cols = cols;
        out_result.grid_rows = rows;
        out_result.total_patches = total;
        out_result.keep_mask.assign(total, 0U);
        out_result.patch_l1_scores.assign(total, 0.0F);
        out_result.active_indices.clear();

        const bool force_keyframe =
            (previous == nullptr) ||
            (config_.keyframe_interval > 0 &&
             (current.frame_index % config_.keyframe_interval) == 0);
        out_result.is_keyframe = force_keyframe;

        if (force_keyframe) {
            out_result.keep_mask.assign(total, 1U);
            out_result.patch_l1_scores.assign(total, 1.0F);
            for (std::uint32_t i = 0; i < total; ++i) {
                out_result.active_indices.push_back(i);
            }
            out_result.active_patches = total;
            out_result.pruned_ratio = 0.0F;
            out_result.ood_scene_spike = false;
            return true;
        }

        const std::size_t frame_bytes = current.pixels.size() * sizeof(float);
        std::memcpy([buf_current_ contents], current.pixels.data(), frame_bytes);
        std::memcpy([buf_previous_ contents], previous->pixels.data(), frame_bytes);

        MetalDiffParams params{
            width_, height_, channels_, config_.patch_size, cols, config_.diff_threshold};

        @autoreleasepool {
            id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pipeline_];
            [enc setBuffer:buf_current_ offset:0 atIndex:0];
            [enc setBuffer:buf_previous_ offset:0 atIndex:1];
            [enc setBuffer:buf_mask_ offset:0 atIndex:2];
            [enc setBuffer:buf_scores_ offset:0 atIndex:3];
            [enc setBytes:&params length:sizeof(params) atIndex:4];

            MTLSize grid = MTLSizeMake(cols, rows, 1);
            MTLSize tg = MTLSizeMake(
                std::min<NSUInteger>(8, cols), std::min<NSUInteger>(8, rows), 1);
            [enc dispatchThreads:grid threadsPerThreadgroup:tg];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
        }

        const auto* mask_ptr = static_cast<const std::uint8_t*>([buf_mask_ contents]);
        const auto* score_ptr = static_cast<const float*>([buf_scores_ contents]);
        std::memcpy(out_result.keep_mask.data(), mask_ptr, total * sizeof(std::uint8_t));
        std::memcpy(out_result.patch_l1_scores.data(), score_ptr, total * sizeof(float));

        std::uint32_t kept = 0;
        for (std::uint32_t i = 0; i < total; ++i) {
            if (out_result.keep_mask[i] != 0U) {
                out_result.active_indices.push_back(i);
                ++kept;
            }
        }
        out_result.active_patches = kept;
        const float active_ratio =
            (total > 0) ? static_cast<float>(kept) / static_cast<float>(total) : 0.0F;
        out_result.pruned_ratio = 1.0F - active_ratio;
        out_result.ood_scene_spike = (active_ratio >= config_.ood_spike_ratio);
        return true;
    }

    const char* backend_name() const noexcept override { return "apple-metal"; }

private:
    std::uint32_t width_ = 0;
    std::uint32_t height_ = 0;
    std::uint32_t channels_ = 0;
    PatchPrunerConfig config_;

    id<MTLDevice> device_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    id<MTLComputePipelineState> pipeline_ = nil;
    id<MTLBuffer> buf_current_ = nil;
    id<MTLBuffer> buf_previous_ = nil;
    id<MTLBuffer> buf_mask_ = nil;
    id<MTLBuffer> buf_scores_ = nil;
};

std::unique_ptr<ITokenPruner> create_token_pruner(bool prefer_metal) {
    if (prefer_metal && MTLCreateSystemDefaultDevice() != nil) {
        return std::make_unique<MetalTokenPruner>();
    }
    return std::make_unique<CpuTokenPruner>();
}

#endif  // __APPLE__ && EDGE_VLA_ENABLE_METAL

}  // namespace edge_vla
