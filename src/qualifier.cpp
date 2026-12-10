#include "qualifier.hpp"

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>

namespace edge_vla {

namespace {

bool extract_json_number(const std::string& json,
                         const std::string& key,
                         double& out_val) {
    const std::string needle = "\"" + key + "\"";
    const std::size_t pos = json.find(needle);
    if (pos == std::string::npos) {
        return false;
    }
    const std::size_t colon = json.find(':', pos + needle.size());
    if (colon == std::string::npos) {
        return false;
    }
    const char* start = json.c_str() + colon + 1;
    char* end = nullptr;
    const double v = std::strtod(start, &end);
    if (end == start) {
        return false;
    }
    out_val = v;
    return true;
}

}  // namespace

bool QualificationGate::load_budget_spec(const std::filesystem::path& path,
                                         BudgetSpec& out_spec,
                                         std::string& out_error) {
    std::ifstream ifs(path);
    if (!ifs) {
        out_error = "Failed to open budget spec: " + path.string();
        return false;
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    const std::string text = ss.str();

    double tmp = 0.0;
    if (!extract_json_number(text, "max_p99_latency_ms", tmp)) {
        out_error = "Missing max_p99_latency_ms in budget spec";
        return false;
    }
    out_spec.max_p99_latency_ms = tmp;

    if (!extract_json_number(text, "max_peak_ram_mb", tmp)) {
        out_error = "Missing max_peak_ram_mb in budget spec";
        return false;
    }
    out_spec.max_peak_ram_mb = tmp;

    if (!extract_json_number(text, "min_accuracy_match", tmp)) {
        out_error = "Missing min_accuracy_match in budget spec";
        return false;
    }
    out_spec.min_accuracy_match = tmp;

    if (extract_json_number(text, "max_ood_unflagged_rate", tmp)) {
        out_spec.max_ood_unflagged_rate = tmp;
    }
    if (extract_json_number(text, "min_confidence_threshold", tmp)) {
        out_spec.min_confidence_threshold = static_cast<float>(tmp);
    }
    return true;
}

QualificationReport QualificationGate::evaluate(
    const BudgetSpec& spec,
    const TelemetryCollector& collector,
    const std::vector<std::string>& golden_labels) {
    QualificationReport report;
    report.summary = collector.summarize();
    report.passed = true;

    const auto& frames = collector.entries();
    if (frames.empty()) {
        report.passed = false;
        report.failure_reasons.push_back("No frames processed");
        return report;
    }

    if (!golden_labels.empty()) {
        const std::size_t compared = std::min(frames.size(), golden_labels.size());
        std::size_t matches = 0;
        for (std::size_t i = 0; i < compared; ++i) {
            if (frames[i].action_label == golden_labels[i]) {
                ++matches;
            }
        }
        report.accuracy_match =
            static_cast<double>(matches) / static_cast<double>(compared);
    }

    std::size_t low_conf_unflagged = 0;
    for (const FrameTelemetry& f : frames) {
        if (f.confidence < spec.min_confidence_threshold && !f.ood_flagged) {
            ++low_conf_unflagged;
        }
    }
    report.ood_unflagged_rate =
        static_cast<double>(low_conf_unflagged) / static_cast<double>(frames.size());

    if (report.summary.p99_ms > spec.max_p99_latency_ms) {
        report.passed = false;
        report.failure_reasons.push_back("P99 latency exceeded budget");
    }
    if (report.summary.peak_ram_mb > spec.max_peak_ram_mb) {
        report.passed = false;
        report.failure_reasons.push_back("Peak RSS RAM exceeded budget");
    }
    if (report.accuracy_match < spec.min_accuracy_match) {
        report.passed = false;
        report.failure_reasons.push_back("Accuracy match below budget floor");
    }
    if (report.ood_unflagged_rate > spec.max_ood_unflagged_rate) {
        report.passed = false;
        report.failure_reasons.push_back("Unflagged low-confidence/OOD rate too high");
    }

    return report;
}

bool QualificationGate::write_report(const std::filesystem::path& path,
                                     const QualificationReport& report) {
    std::ofstream ofs(path);
    if (!ofs) {
        return false;
    }
    ofs << std::fixed << std::setprecision(4);
    ofs << "{\n"
        << "  \"status\": \"" << (report.passed ? "PASS" : "FAIL") << "\",\n"
        << "  \"frame_count\": " << report.summary.frame_count << ",\n"
        << "  \"p50_ms\": " << report.summary.p50_ms << ",\n"
        << "  \"p95_ms\": " << report.summary.p95_ms << ",\n"
        << "  \"p99_ms\": " << report.summary.p99_ms << ",\n"
        << "  \"peak_ram_mb\": " << report.summary.peak_ram_mb << ",\n"
        << "  \"accuracy_match\": " << report.accuracy_match << ",\n"
        << "  \"ood_unflagged_rate\": " << report.ood_unflagged_rate << ",\n"
        << "  \"failure_reasons\": [";
    for (std::size_t i = 0; i < report.failure_reasons.size(); ++i) {
        ofs << "\"" << report.failure_reasons[i] << "\"";
        if (i + 1 < report.failure_reasons.size()) {
            ofs << ", ";
        }
    }
    ofs << "]\n}\n";
    return ofs.good();
}

}  // namespace edge_vla
