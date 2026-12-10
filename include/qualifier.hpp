#pragma once

#include <filesystem>
#include <string>
#include <vector>

#include "telemetry.hpp"

namespace edge_vla {

/// Strict PASS/FAIL thresholds loaded from `configs/budget_spec.json`.
struct BudgetSpec {
    double max_p99_latency_ms = 35.0;
    double max_peak_ram_mb = 512.0;
    double min_accuracy_match = 0.90;
    double max_ood_unflagged_rate = 0.05;
    float min_confidence_threshold = 0.60F;
};

/// Result of running the Waymo-style automated qualification gate.
struct QualificationReport {
    bool passed = false;
    TelemetrySummary summary;
    double accuracy_match = 1.0;
    double ood_unflagged_rate = 0.0;
    std::vector<std::string> failure_reasons;
};

/// Loads `budget_spec.json` and evaluates runtime telemetry vs. golden baseline.
class QualificationGate {
public:
    static bool load_budget_spec(const std::filesystem::path& path,
                                 BudgetSpec& out_spec,
                                 std::string& out_error);

    static QualificationReport evaluate(
        const BudgetSpec& spec,
        const TelemetryCollector& collector,
        const std::vector<std::string>& golden_labels);

    static bool write_report(const std::filesystem::path& path,
                             const QualificationReport& report);
};

}  // namespace edge_vla
