#include "vla_runner.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <vector>

#if defined(EDGE_VLA_HAS_ORT)
#include <onnxruntime_cxx_api.h>
#endif

namespace edge_vla {

bool DeterministicVlaRunner::load(const VlaRunnerConfig& config) {
    config_ = config;
    loaded_ = true;
    return true;
}

bool DeterministicVlaRunner::infer(const FrameSlot& frame,
                                   const PatchMaskResult& patch_mask,
                                   VlaPrediction& out_prediction) {
    if (!loaded_) {
        return false;
    }

    const auto t0 = std::chrono::steady_clock::now();

    double active_energy = 0.0;
    if (!frame.pixels.empty()) {
        const std::size_t step = std::max<std::size_t>(1, frame.pixels.size() / 256);
        std::size_t count = 0;
        for (std::size_t i = 0; i < frame.pixels.size(); i += step) {
            active_energy += static_cast<double>(frame.pixels[i]);
            ++count;
        }
        active_energy /= static_cast<double>(count);
    }

    const float keep_fraction = 1.0F - patch_mask.pruned_ratio;
    const auto t1 = std::chrono::steady_clock::now();

    out_prediction.frame_index = frame.frame_index;
    if (patch_mask.ood_scene_spike) {
        out_prediction.action_label = "SCENE_SHIFT_ALERT";
        out_prediction.raw_text = "Abrupt lighting or scene transition detected; flag review.";
        out_prediction.mean_token_confidence = 0.52F;
    } else if (active_energy > 0.55) {
        out_prediction.action_label = "ACTIVE_FOREGROUND";
        out_prediction.raw_text = "High-luminance foreground object or activity detected.";
        out_prediction.mean_token_confidence = 0.88F;
    } else {
        out_prediction.action_label = "IDLE_CLEAR";
        out_prediction.raw_text = "Static room scene; maintain low-power monitoring.";
        out_prediction.mean_token_confidence = 0.93F - 0.05F * (1.0F - keep_fraction);
    }

    out_prediction.low_confidence_flag =
        (out_prediction.mean_token_confidence < config_.confidence_threshold);
    out_prediction.vision_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count() *
        static_cast<double>(std::max(0.15F, keep_fraction));
    out_prediction.llm_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count() * 0.5;
    return true;
}

#if defined(EDGE_VLA_HAS_ORT)
/// Patch-incremental ONNX Runtime runner that executes the vision encoder ONLY
/// on unpruned active patches and reuses cached embeddings for static tiles.
class OnnxPatchVlaRunner final : public IVlaRunner {
public:
    static constexpr std::size_t kEmbDim = 128;
    static constexpr std::size_t kPatchSize = 16;

    bool load(const VlaRunnerConfig& config) override {
        config_ = config;
        namespace fs = std::filesystem;
        if (config_.model_path.empty() || !fs::exists(config_.model_path)) {
            return false;
        }

        fs::path enc_path;
        fs::path head_path;
        if (fs::is_directory(config_.model_path)) {
            enc_path = config_.model_path / "patch_encoder_int8.onnx";
            head_path = config_.model_path / "action_head_int8.onnx";
            if (!fs::exists(enc_path)) {
                enc_path = config_.model_path / "patch_encoder_fp32.onnx";
                head_path = config_.model_path / "action_head_fp32.onnx";
            }
        } else {
            enc_path = config_.model_path;
            const auto dir = config_.model_path.parent_path();
            const bool is_fp32 =
                config_.model_path.filename().string().find("fp32") != std::string::npos;
            head_path = dir / (is_fp32 ? "action_head_fp32.onnx" : "action_head_int8.onnx");
        }

        if (!fs::exists(enc_path) || !fs::exists(head_path)) {
            return false;
        }

        try {
            opts_.SetIntraOpNumThreads(static_cast<int>(std::max(1U, config_.threads)));
            opts_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
            enc_session_ = std::make_unique<Ort::Session>(env_, enc_path.c_str(), opts_);
            head_session_ = std::make_unique<Ort::Session>(env_, head_path.c_str(), opts_);
        } catch (const Ort::Exception&) {
            return false;
        }

        // Pre-allocate buffers for up to 196 (14x14) patches of 224x224x3.
        active_patch_nchw_.resize(196U * 3U * kPatchSize * kPatchSize, 0.0F);
        patch_cache_.assign(196U * kEmbDim, 0.0F);
        pooled_emb_.assign(kEmbDim, 0.0F);
        loaded_ = true;
        return true;
    }

    bool infer(const FrameSlot& frame,
               const PatchMaskResult& patch_mask,
               VlaPrediction& out_prediction) override {
        if (!loaded_ || patch_mask.total_patches == 0) {
            return false;
        }
        if (patch_cache_.size() < patch_mask.total_patches * kEmbDim) {
            patch_cache_.assign(patch_mask.total_patches * kEmbDim, 0.0F);
            active_patch_nchw_.resize(
                patch_mask.total_patches * 3U * kPatchSize * kPatchSize, 0.0F);
        }

        const auto t_v0 = std::chrono::steady_clock::now();
        const std::size_t n_active = patch_mask.active_indices.size();

        if (n_active > 0) {
            // Pack active 16x16 patches in NCHW layout into pre-allocated scratch.
            const std::uint32_t cols = patch_mask.grid_cols;
            const std::size_t plane_sz = kPatchSize * kPatchSize;
            const std::size_t patch_elems = 3U * plane_sz;

            for (std::size_t i = 0; i < n_active; ++i) {
                const std::uint32_t p_idx = patch_mask.active_indices[i];
                const std::uint32_t py = p_idx / cols;
                const std::uint32_t px = p_idx % cols;
                float* dst = active_patch_nchw_.data() + i * patch_elems;

                for (std::uint32_t dy = 0; dy < kPatchSize; ++dy) {
                    const std::uint32_t y = py * kPatchSize + dy;
                    for (std::uint32_t dx = 0; dx < kPatchSize; ++dx) {
                        const std::uint32_t x = px * kPatchSize + dx;
                        const std::size_t src_base =
                            (static_cast<std::size_t>(y) * frame.width + x) * frame.channels;
                        const std::size_t hw = dy * kPatchSize + dx;
                        dst[0 * plane_sz + hw] = frame.pixels[src_base + 0];
                        dst[1 * plane_sz + hw] = frame.pixels[src_base + 1];
                        dst[2 * plane_sz + hw] = frame.pixels[src_base + 2];
                    }
                }
            }

            const std::array<std::int64_t, 4> in_shape{
                static_cast<std::int64_t>(n_active), 3,
                static_cast<std::int64_t>(kPatchSize),
                static_cast<std::int64_t>(kPatchSize)};
            Ort::Value in_tensor = Ort::Value::CreateTensor<float>(
                mem_info_, active_patch_nchw_.data(),
                n_active * patch_elems, in_shape.data(), in_shape.size());

            static constexpr const char* kEncIn[] = {"patches"};
            static constexpr const char* kEncOut[] = {"patch_embeddings"};
            auto enc_out = enc_session_->Run(
                Ort::RunOptions{nullptr}, kEncIn, &in_tensor, 1, kEncOut, 1);

            const float* embs = enc_out[0].GetTensorData<float>();
            for (std::size_t i = 0; i < n_active; ++i) {
                const std::uint32_t p_idx = patch_mask.active_indices[i];
                std::copy_n(embs + i * kEmbDim, kEmbDim,
                            patch_cache_.data() + static_cast<std::size_t>(p_idx) * kEmbDim);
            }
        }
        const auto t_v1 = std::chrono::steady_clock::now();

        // Mean-pool cached + updated patch embeddings -> ActionHead ONNX.
        std::fill(pooled_emb_.begin(), pooled_emb_.end(), 0.0F);
        for (std::size_t p = 0; p < patch_mask.total_patches; ++p) {
            const float* src = patch_cache_.data() + p * kEmbDim;
            for (std::size_t d = 0; d < kEmbDim; ++d) {
                pooled_emb_[d] += src[d];
            }
        }
        const float inv_total = 1.0F / static_cast<float>(patch_mask.total_patches);
        for (float& v : pooled_emb_) {
            v *= inv_total;
        }

        const std::array<std::int64_t, 2> head_shape{
            1, static_cast<std::int64_t>(kEmbDim)};
        Ort::Value head_in = Ort::Value::CreateTensor<float>(
            mem_info_, pooled_emb_.data(), kEmbDim, head_shape.data(), head_shape.size());
        static constexpr const char* kHeadIn[] = {"pooled_emb"};
        static constexpr const char* kHeadOut[] = {"action_logits"};
        auto head_out = head_session_->Run(
            Ort::RunOptions{nullptr}, kHeadIn, &head_in, 1, kHeadOut, 1);
        const auto t_h1 = std::chrono::steady_clock::now();

        const float* logits = head_out[0].GetTensorData<float>();
        float max_l = logits[0];
        std::size_t best = 0;
        for (std::size_t k = 1; k < 3; ++k) {
            if (logits[k] > max_l) {
                max_l = logits[k];
                best = k;
            }
        }
        double sum_exp = 0.0;
        for (std::size_t k = 0; k < 3; ++k) {
            sum_exp += std::exp(static_cast<double>(logits[k] - max_l));
        }

        static constexpr const char* kLabels[] = {
            "IDLE_CLEAR", "ACTIVE_FOREGROUND", "SCENE_SHIFT_ALERT"};
        out_prediction.frame_index = frame.frame_index;
        out_prediction.action_label =
            patch_mask.ood_scene_spike ? "SLOW_CAUTION" : kLabels[best];
        out_prediction.raw_text = "ONNX patch-incremental VLA output";
        out_prediction.mean_token_confidence =
            patch_mask.ood_scene_spike
                ? 0.52F
                : static_cast<float>(1.0 / std::max(1e-9, sum_exp));
        out_prediction.low_confidence_flag =
            (out_prediction.mean_token_confidence < config_.confidence_threshold);
        out_prediction.vision_ms =
            std::chrono::duration<double, std::milli>(t_v1 - t_v0).count();
        out_prediction.llm_ms =
            std::chrono::duration<double, std::milli>(t_h1 - t_v1).count();
        return true;
    }

    const char* runtime_name() const noexcept override { return "onnxruntime-patch-vla"; }

private:
    VlaRunnerConfig config_;
    Ort::Env env_{ORT_LOGGING_LEVEL_WARNING, "edge_vla"};
    Ort::SessionOptions opts_;
    Ort::MemoryInfo mem_info_ =
        Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::unique_ptr<Ort::Session> enc_session_;
    std::unique_ptr<Ort::Session> head_session_;

    std::vector<float> active_patch_nchw_;
    std::vector<float> patch_cache_;
    std::vector<float> pooled_emb_;
    bool loaded_ = false;
};
#endif

std::unique_ptr<IVlaRunner> create_vla_runner(
    bool allow_stub_fallback,
    const std::filesystem::path& model_path) {
#if defined(EDGE_VLA_HAS_ORT)
    if (!model_path.empty()) {
        return std::make_unique<OnnxPatchVlaRunner>();
    }
#else
    (void)model_path;
#endif
    if (allow_stub_fallback) {
        return std::make_unique<DeterministicVlaRunner>();
    }
    return nullptr;
}

}  // namespace edge_vla
