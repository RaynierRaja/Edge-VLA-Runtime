#include "cli_options.hpp"

#include <cstdlib>
#include <sstream>
#include <string_view>

namespace edge_vla {

namespace {

bool parse_float(std::string_view text, float& out) {
    if (text.empty()) {
        return false;
    }
    std::string copy(text);
    char* end = nullptr;
    const float value = std::strtof(copy.c_str(), &end);
    if (end == copy.c_str() || *end != '\0') {
        return false;
    }
    out = value;
    return true;
}

bool parse_uint32(std::string_view text, std::uint32_t& out) {
    if (text.empty() || text.front() == '-') {
        return false;
    }
    std::string copy(text);
    char* end = nullptr;
    const unsigned long value = std::strtoul(copy.c_str(), &end, 10);
    if (end == copy.c_str() || *end != '\0') {
        return false;
    }
    out = static_cast<std::uint32_t>(value);
    return true;
}

}  // namespace

CliParseResult parse_cli_args(int argc, const char* const* argv) {
    CliParseResult result;
    result.ok = true;

    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);

        auto require_value = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                result.ok = false;
                result.error = std::string("Missing value for ") + flag;
                return nullptr;
            }
            return argv[++i];
        };

        if (arg == "-h" || arg == "--help") {
            result.options.show_help = true;
            return result;
        }
        if (arg == "--stream") {
            const char* val = require_value("--stream");
            if (!val) return result;
            result.options.stream_dir = val;
        } else if (arg == "--model") {
            const char* val = require_value("--model");
            if (!val) return result;
            result.options.model_path = val;
        } else if (arg == "--qualify") {
            const char* val = require_value("--qualify");
            if (!val) return result;
            result.options.qualify_spec = val;
        } else if (arg == "--diff-threshold") {
            const char* val = require_value("--diff-threshold");
            if (!val) return result;
            if (!parse_float(val, result.options.diff_threshold) ||
                result.options.diff_threshold < 0.0F) {
                result.ok = false;
                result.error = "Invalid --diff-threshold (expected non-negative float)";
                return result;
            }
        } else if (arg == "--keyframe-interval") {
            const char* val = require_value("--keyframe-interval");
            if (!val) return result;
            if (!parse_uint32(val, result.options.keyframe_interval) ||
                result.options.keyframe_interval == 0) {
                result.ok = false;
                result.error = "Invalid --keyframe-interval (expected integer >= 1)";
                return result;
            }
        } else {
            result.ok = false;
            result.error = "Unknown argument: " + std::string(arg);
            return result;
        }
    }

    return result;
}

std::string cli_usage_text(const char* program_name) {
    std::ostringstream oss;
    oss << "Usage: " << (program_name ? program_name : "edge_vla_runtime") << " [options]\n"
        << "Options:\n"
        << "  --stream <dir>             Directory of sequential camera frames\n"
        << "  --model <path>             Path to quantized VLM/VLA model file\n"
        << "  --qualify <spec.json>      Run PASS/FAIL qualification against budget spec\n"
        << "  --diff-threshold <float>   Patch difference threshold (default: 0.05)\n"
        << "  --keyframe-interval <int>  Full-frame refresh interval (default: 10)\n"
        << "  -h, --help                 Show this help message\n";
    return oss.str();
}

}  // namespace edge_vla
