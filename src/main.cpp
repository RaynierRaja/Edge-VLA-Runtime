#include "cli_options.hpp"
#include "frame_stream.hpp"
#include "qualifier.hpp"
#include "telemetry.hpp"
#include "token_pruner.hpp"
#include "vla_runner.hpp"

#include <chrono>
#include <iostream>

int main(int argc, char** argv) {
    const edge_vla::CliParseResult parsed = edge_vla::parse_cli_args(argc, argv);
    if (!parsed.ok) {
        std::cerr << "Error: " << parsed.error << "\n\n"
                  << edge_vla::cli_usage_text(argc > 0 ? argv[0] : nullptr);
        return 1;
    }

    if (parsed.options.show_help || argc == 1) {
        std::cout << edge_vla::cli_usage_text(argc > 0 ? argv[0] : nullptr);
        return 0;
    }

    if (parsed.options.stream_dir.empty()) {
        std::cerr << "Error: --stream <dir> is required.\n";
        return 1;
    }

    constexpr std::uint32_t kWidth = 224;
    constexpr std::uint32_t kHeight = 224;
    constexpr std::uint32_t kChannels = 3;

    edge_vla::StaticFrameRingBuffer ring;
    if (!ring.initialize(4, kWidth, kHeight, kChannels)) {
        std::cerr << "Failed to initialize frame ring buffer.\n";
        return 1;
    }

    edge_vla::FrameStreamLoader loader;
    if (!loader.open(parsed.options.stream_dir, kWidth, kHeight)) {
        std::cerr << "Stream error: " << loader.last_error() << "\n";
        return 1;
    }

    auto pruner = edge_vla::create_token_pruner(true);
    edge_vla::PatchPrunerConfig pruner_cfg;
    pruner_cfg.diff_threshold = parsed.options.diff_threshold;
    pruner_cfg.keyframe_interval = parsed.options.keyframe_interval;
    if (!pruner->initialize(kWidth, kHeight, kChannels, pruner_cfg)) {
        std::cerr << "Failed to initialize token pruner.\n";
        return 1;
    }

    auto runner = edge_vla::create_vla_runner(true, parsed.options.model_path);
    edge_vla::VlaRunnerConfig runner_cfg;
    runner_cfg.model_path = parsed.options.model_path;
    if (!runner->load(runner_cfg)) {
        std::cerr << "Failed to initialize VLA runner.\n";
        return 1;
    }

    edge_vla::TelemetryCollector telemetry(loader.total_frames());
    edge_vla::PatchMaskResult mask_result;
    edge_vla::VlaPrediction pred;

    while (loader.has_next()) {
        if (!loader.read_next(ring)) {
            std::cerr << "Frame read error: " << loader.last_error() << "\n";
            return 1;
        }
        const edge_vla::FrameSlot* curr = ring.get_recent(0);
        const edge_vla::FrameSlot* prev = ring.get_recent(1);
        if (curr == nullptr) {
            return 1;
        }

        const auto t_diff0 = std::chrono::steady_clock::now();
        if (!pruner->compute_mask(*curr, prev, mask_result)) {
            std::cerr << "Token pruner failed.\n";
            return 1;
        }
        const auto t_diff1 = std::chrono::steady_clock::now();

        if (!runner->infer(*curr, mask_result, pred)) {
            std::cerr << "VLA inference failed.\n";
            return 1;
        }
        const auto t_end = std::chrono::steady_clock::now();

        edge_vla::FrameTelemetry ft;
        ft.frame_index = curr->frame_index;
        ft.metal_diff_ms =
            std::chrono::duration<double, std::milli>(t_diff1 - t_diff0).count();
        ft.vision_ms = pred.vision_ms;
        ft.llm_ms = pred.llm_ms;
        ft.total_ms =
            std::chrono::duration<double, std::milli>(t_end - t_diff0).count();
        ft.pruned_ratio = mask_result.pruned_ratio;
        ft.confidence = pred.mean_token_confidence;
        ft.peak_ram_mb = edge_vla::TelemetryCollector::query_peak_rss_mb();
        ft.ood_flagged = mask_result.ood_scene_spike || pred.low_confidence_flag;
        ft.action_label = pred.action_label;
        telemetry.record(ft);
    }

    telemetry.write_json("telemetry_output.json");

    if (!parsed.options.qualify_spec.empty()) {
        edge_vla::BudgetSpec spec;
        std::string err;
        if (!edge_vla::QualificationGate::load_budget_spec(
                parsed.options.qualify_spec, spec, err)) {
            std::cerr << "Qualification spec error: " << err << "\n";
            return 1;
        }
        const edge_vla::QualificationReport report =
            edge_vla::QualificationGate::evaluate(spec, telemetry, {});
        edge_vla::QualificationGate::write_report("qualification_report.json", report);
        std::cout << "Qualification: " << (report.passed ? "PASS" : "FAIL")
                  << " (p99=" << report.summary.p99_ms << " ms, ram="
                  << report.summary.peak_ram_mb << " MB)\n";
        return report.passed ? 0 : 2;
    }

    const auto summary = telemetry.summarize();
    std::cout << "Processed " << summary.frame_count << " frames ("
              << pruner->backend_name() << " / " << runner->runtime_name()
              << "), p99=" << summary.p99_ms << " ms\n";
    return 0;
}
