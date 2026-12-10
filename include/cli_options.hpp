#pragma once

#include <cstdint>
#include <filesystem>
#include <string>

namespace edge_vla {

/// Command-line configuration for the edge-vla-runtime CLI.
struct CliOptions {
    std::filesystem::path stream_dir;
    std::filesystem::path model_path;
    std::filesystem::path qualify_spec;
    float diff_threshold = 0.05F;
    std::uint32_t keyframe_interval = 10;
    bool show_help = false;
};

/// Result of parsing CLI arguments.
struct CliParseResult {
    bool ok = false;
    CliOptions options;
    std::string error;
};

/// Parse command-line arguments into CliOptions.
CliParseResult parse_cli_args(int argc, const char* const* argv);

/// Return formatted CLI usage instructions.
std::string cli_usage_text(const char* program_name);

}  // namespace edge_vla
