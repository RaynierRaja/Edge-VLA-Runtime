#include <gtest/gtest.h>

#include <cstdint>
#include <vector>

#include "frame_stream.hpp"
#include "qualifier.hpp"
#include "telemetry.hpp"
#include "token_pruner.hpp"
#include "vla_runner.hpp"

namespace {

TEST(StaticFrameRingBufferTest, WrapsAroundWithoutReallocation) {
    edge_vla::StaticFrameRingBuffer ring;
    ASSERT_TRUE(ring.initialize(2, 4, 4, 3));

    const std::size_t expected_bytes = 4U * 4U * 3U;
    std::vector<std::uint8_t> frame0(expected_bytes, 10U);
    std::vector<std::uint8_t> frame1(expected_bytes, 100U);
    std::vector<std::uint8_t> frame2(expected_bytes, 200U);

    ASSERT_TRUE(ring.push_rgb_u8(0, 0.0, frame0.data(), frame0.size()));
    const float* slot0_ptr = ring.get_recent(0)->pixels.data();

    ASSERT_TRUE(ring.push_rgb_u8(1, 33.3, frame1.data(), frame1.size()));
    ASSERT_TRUE(ring.push_rgb_u8(2, 66.6, frame2.data(), frame2.size()));

    EXPECT_EQ(ring.size(), 2U);
    EXPECT_EQ(ring.get_recent(0)->frame_index, 2U);
    EXPECT_EQ(ring.get_recent(1)->frame_index, 1U);
    EXPECT_EQ(ring.get_recent(2), nullptr);
    // Slot 0 buffer memory was reused in-place when frame 2 wrapped around.
    EXPECT_EQ(ring.get_recent(0)->pixels.data(), slot0_ptr);
}

TEST(CpuTokenPrunerTest, PrunesIdenticalFramesAndFlagsOodSpike) {
    edge_vla::StaticFrameRingBuffer ring;
    ASSERT_TRUE(ring.initialize(3, 32, 32, 3));

    const std::size_t bytes = 32U * 32U * 3U;
    std::vector<std::uint8_t> black(bytes, 0U);
    std::vector<std::uint8_t> white(bytes, 255U);

    ASSERT_TRUE(ring.push_rgb_u8(0, 0.0, black.data(), black.size()));
    ASSERT_TRUE(ring.push_rgb_u8(1, 33.3, black.data(), black.size()));
    ASSERT_TRUE(ring.push_rgb_u8(2, 66.6, white.data(), white.size()));

    edge_vla::CpuTokenPruner pruner;
    edge_vla::PatchPrunerConfig cfg;
    cfg.patch_size = 16;
    cfg.diff_threshold = 0.05F;
    cfg.keyframe_interval = 10;
    cfg.ood_spike_ratio = 0.80F;
    ASSERT_TRUE(pruner.initialize(32, 32, 3, cfg));

    edge_vla::PatchMaskResult res;
    // Frame 0 (keyframe): 0% pruned.
    ASSERT_TRUE(pruner.compute_mask(*ring.get_recent(2), nullptr, res));
    EXPECT_TRUE(res.is_keyframe);
    EXPECT_FLOAT_EQ(res.pruned_ratio, 0.0F);
    EXPECT_EQ(res.active_patches, 4U);

    // Frame 1 (identical to frame 0): 100% pruned.
    ASSERT_TRUE(pruner.compute_mask(*ring.get_recent(1), ring.get_recent(2), res));
    EXPECT_FALSE(res.is_keyframe);
    EXPECT_FLOAT_EQ(res.pruned_ratio, 1.0F);
    EXPECT_EQ(res.active_patches, 0U);

    // Frame 2 (sudden full white flash): OOD scene spike flagged.
    ASSERT_TRUE(pruner.compute_mask(*ring.get_recent(0), ring.get_recent(1), res));
    EXPECT_TRUE(res.ood_scene_spike);
    EXPECT_EQ(res.active_patches, 4U);
}

TEST(QualificationGateTest, EnforcesLatencyAndAccuracyBudgets) {
    edge_vla::TelemetryCollector collector(4);
    collector.record({0, 0.2, 2.0, 3.0, 5.2, 0.0F, 0.92F, 48.0, false, "CRUISE_KEEP_LANE"});
    collector.record({1, 0.2, 0.5, 3.0, 3.7, 0.75F, 0.90F, 48.0, false, "CRUISE_KEEP_LANE"});
    collector.record({2, 0.2, 3.0, 3.0, 6.2, 0.0F, 0.50F, 48.0, true, "SLOW_CAUTION"});

    edge_vla::BudgetSpec strict_pass;
    strict_pass.max_p99_latency_ms = 10.0;
    strict_pass.max_peak_ram_mb = 256.0;
    strict_pass.min_accuracy_match = 1.0;

    const std::vector<std::string> golden = {
        "CRUISE_KEEP_LANE", "CRUISE_KEEP_LANE", "SLOW_CAUTION"};

    const auto pass_report =
        edge_vla::QualificationGate::evaluate(strict_pass, collector, golden);
    EXPECT_TRUE(pass_report.passed);

    edge_vla::BudgetSpec impossible_latency = strict_pass;
    impossible_latency.max_p99_latency_ms = 2.0;
    const auto fail_report =
        edge_vla::QualificationGate::evaluate(impossible_latency, collector, golden);
    EXPECT_FALSE(fail_report.passed);
    EXPECT_FALSE(fail_report.failure_reasons.empty());
}

#if defined(__APPLE__) && defined(EDGE_VLA_ENABLE_METAL)
TEST(MetalTokenPrunerTest, MatchesCpuReferenceMask) {
    edge_vla::StaticFrameRingBuffer ring;
    ASSERT_TRUE(ring.initialize(2, 64, 64, 3));

    const std::size_t bytes = 64U * 64U * 3U;
    std::vector<std::uint8_t> f0(bytes, 30U);
    std::vector<std::uint8_t> f1(bytes, 30U);
    // Modify top-left 16x16 patch only.
    for (std::size_t y = 0; y < 16; ++y) {
        for (std::size_t x = 0; x < 16; ++x) {
            const std::size_t idx = (y * 64U + x) * 3U;
            f1[idx] = 220U;
        }
    }
    ASSERT_TRUE(ring.push_rgb_u8(0, 0.0, f0.data(), f0.size()));
    ASSERT_TRUE(ring.push_rgb_u8(1, 33.3, f1.data(), f1.size()));

    edge_vla::PatchPrunerConfig cfg;
    cfg.patch_size = 16;
    cfg.diff_threshold = 0.05F;
    cfg.keyframe_interval = 10;

    edge_vla::CpuTokenPruner cpu;
    auto metal = edge_vla::create_token_pruner(true);
    ASSERT_TRUE(cpu.initialize(64, 64, 3, cfg));
    if (!metal->initialize(64, 64, 3, cfg)) {
        GTEST_SKIP() << "Metal GPU unavailable in current execution context";
    }

    edge_vla::PatchMaskResult cpu_res;
    edge_vla::PatchMaskResult metal_res;
    ASSERT_TRUE(cpu.compute_mask(*ring.get_recent(0), ring.get_recent(1), cpu_res));
    ASSERT_TRUE(metal->compute_mask(*ring.get_recent(0), ring.get_recent(1), metal_res));

    EXPECT_EQ(cpu_res.keep_mask, metal_res.keep_mask);
    EXPECT_EQ(cpu_res.active_patches, metal_res.active_patches);
    EXPECT_EQ(metal_res.active_patches, 1U);
}
#endif

}  // namespace
