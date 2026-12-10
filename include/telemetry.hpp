#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace edge_vla {

/// Per-frame timing, pruning, memory, and uncertainty record.
struct FrameTelemetry {
    std::uint64_t frame_index = 0;
    double metal_diff_ms = 0.0;
    double vision_ms = 0.0;
    double llm_ms = 0.0;
    double total_ms = 0.0;
    float pruned_ratio = 0.0F;
    float confidence = 0.0F;
    double peak_ram_mb = 0.0;
    bool ood_flagged = false;
    std::string action_label;
};

/// Aggregated tail-latency and resource summary across a sequence.
struct TelemetrySummary {
    std::size_t frame_count = 0;
    double p50_ms = 0.0;
    double p95_ms = 0.0;
    double p99_ms = 0.0;
    double max_ms = 0.0;
    double mean_pruned_ratio = 0.0;
    double peak_ram_mb = 0.0;
    std::size_t ood_flagged_count = 0;
    std::size_t low_confidence_count = 0;
};

/// Pre-allocated telemetry collector and JSON serializer.
class TelemetryCollector {
public:
    explicit TelemetryCollector(std::size_t reserve_frames = 4096);

    void record(const FrameTelemetry& entry);
    TelemetrySummary summarize() const;
    bool write_json(const std::filesystem::path& output_path) const;

    const std::vector<FrameTelemetry>& entries() const noexcept { return entries_; }

    /// Query current process resident high-water mark (MB) on macOS/Linux.
    static double query_peak_rss_mb();

private:
    std::vector<FrameTelemetry> entries_;
};

}  // namespace edge_vla
