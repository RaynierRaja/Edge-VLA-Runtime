#include "telemetry.hpp"

#include <algorithm>
#include <fstream>
#include <iomanip>

#if defined(__APPLE__)
#include <mach/mach.h>
#elif defined(__linux__)
#include <sys/resource.h>
#endif

namespace edge_vla {

namespace {

double percentile_sorted(const std::vector<double>& sorted, double q) {
    if (sorted.empty()) {
        return 0.0;
    }
    const double idx = q * static_cast<double>(sorted.size() - 1);
    const auto lo = static_cast<std::size_t>(idx);
    const std::size_t hi = std::min(lo + 1, sorted.size() - 1);
    const double frac = idx - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

}  // namespace

TelemetryCollector::TelemetryCollector(std::size_t reserve_frames) {
    entries_.reserve(reserve_frames);
}

void TelemetryCollector::record(const FrameTelemetry& entry) {
    entries_.push_back(entry);
}

TelemetrySummary TelemetryCollector::summarize() const {
    TelemetrySummary out;
    out.frame_count = entries_.size();
    if (entries_.empty()) {
        return out;
    }

    std::vector<double> totals;
    totals.reserve(entries_.size());
    double pruned_sum = 0.0;

    for (const FrameTelemetry& e : entries_) {
        totals.push_back(e.total_ms);
        pruned_sum += static_cast<double>(e.pruned_ratio);
        out.peak_ram_mb = std::max(out.peak_ram_mb, e.peak_ram_mb);
        if (e.ood_flagged) {
            ++out.ood_flagged_count;
        }
        if (e.confidence < 0.60F) {
            ++out.low_confidence_count;
        }
    }

    std::sort(totals.begin(), totals.end());
    out.p50_ms = percentile_sorted(totals, 0.50);
    out.p95_ms = percentile_sorted(totals, 0.95);
    out.p99_ms = percentile_sorted(totals, 0.99);
    out.max_ms = totals.back();
    out.mean_pruned_ratio = pruned_sum / static_cast<double>(entries_.size());
    return out;
}

bool TelemetryCollector::write_json(const std::filesystem::path& output_path) const {
    std::ofstream ofs(output_path);
    if (!ofs) {
        return false;
    }

    const TelemetrySummary s = summarize();
    ofs << std::fixed << std::setprecision(4);
    ofs << "{\n"
        << "  \"summary\": {\n"
        << "    \"frame_count\": " << s.frame_count << ",\n"
        << "    \"p50_ms\": " << s.p50_ms << ",\n"
        << "    \"p95_ms\": " << s.p95_ms << ",\n"
        << "    \"p99_ms\": " << s.p99_ms << ",\n"
        << "    \"max_ms\": " << s.max_ms << ",\n"
        << "    \"mean_pruned_ratio\": " << s.mean_pruned_ratio << ",\n"
        << "    \"peak_ram_mb\": " << s.peak_ram_mb << ",\n"
        << "    \"ood_flagged_count\": " << s.ood_flagged_count << "\n"
        << "  },\n"
        << "  \"frames\": [\n";

    for (std::size_t i = 0; i < entries_.size(); ++i) {
        const FrameTelemetry& f = entries_[i];
        ofs << "    {\"frame_index\": " << f.frame_index
            << ", \"metal_diff_ms\": " << f.metal_diff_ms
            << ", \"vision_ms\": " << f.vision_ms
            << ", \"llm_ms\": " << f.llm_ms
            << ", \"total_ms\": " << f.total_ms
            << ", \"pruned_ratio\": " << f.pruned_ratio
            << ", \"confidence\": " << f.confidence
            << ", \"ood_flagged\": " << (f.ood_flagged ? "true" : "false")
            << ", \"action_label\": \"" << f.action_label << "\"}";
        if (i + 1 < entries_.size()) {
            ofs << ",";
        }
        ofs << "\n";
    }
    ofs << "  ]\n}\n";
    return ofs.good();
}

double TelemetryCollector::query_peak_rss_mb() {
#if defined(__APPLE__)
    mach_task_basic_info info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(),
                  MACH_TASK_BASIC_INFO,
                  reinterpret_cast<task_info_t>(&info),
                  &count) == KERN_SUCCESS) {
        return static_cast<double>(info.resident_size) / (1024.0 * 1024.0);
    }
    return 0.0;
#elif defined(__linux__)
    struct rusage ru {};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return static_cast<double>(ru.ru_maxrss) / 1024.0;
    }
    return 0.0;
#else
    return 0.0;
#endif
}

}  // namespace edge_vla
