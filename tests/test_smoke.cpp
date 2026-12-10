#include <gtest/gtest.h>

#include "cli_options.hpp"

namespace {

TEST(CliOptionsTest, ParsesDefaultsWithNoFlags) {
    const char* argv[] = {"edge_vla_runtime"};
    const auto res = edge_vla::parse_cli_args(1, argv);

    ASSERT_TRUE(res.ok);
    EXPECT_FALSE(res.options.show_help);
    EXPECT_FLOAT_EQ(res.options.diff_threshold, 0.05F);
    EXPECT_EQ(res.options.keyframe_interval, 10U);
}

TEST(CliOptionsTest, ParsesAllValidFlags) {
    const char* argv[] = {
        "edge_vla_runtime",
        "--stream", "data/sample_clip",
        "--model", "data/models/vlm.gguf",
        "--qualify", "configs/budget_spec.json",
        "--diff-threshold", "0.12",
        "--keyframe-interval", "25"
    };
    const auto res = edge_vla::parse_cli_args(11, argv);

    ASSERT_TRUE(res.ok) << res.error;
    EXPECT_EQ(res.options.stream_dir, "data/sample_clip");
    EXPECT_EQ(res.options.model_path, "data/models/vlm.gguf");
    EXPECT_EQ(res.options.qualify_spec, "configs/budget_spec.json");
    EXPECT_FLOAT_EQ(res.options.diff_threshold, 0.12F);
    EXPECT_EQ(res.options.keyframe_interval, 25U);
}

TEST(CliOptionsTest, RejectsUnknownFlag) {
    const char* argv[] = {"edge_vla_runtime", "--bogus"};
    const auto res = edge_vla::parse_cli_args(2, argv);

    EXPECT_FALSE(res.ok);
    EXPECT_FALSE(res.error.empty());
}

TEST(CliOptionsTest, RejectsZeroKeyframeInterval) {
    const char* argv[] = {"edge_vla_runtime", "--keyframe-interval", "0"};
    const auto res = edge_vla::parse_cli_args(3, argv);

    EXPECT_FALSE(res.ok);
}

TEST(CliOptionsTest, RejectsNegativeDiffThreshold) {
    const char* argv[] = {"edge_vla_runtime", "--diff-threshold", "-0.1"};
    const auto res = edge_vla::parse_cli_args(3, argv);

    EXPECT_FALSE(res.ok);
}

}  // namespace
