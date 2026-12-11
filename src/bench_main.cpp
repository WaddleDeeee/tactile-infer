#include "tactile/batch_server.h"
#include "tactile/inference_engine.h"
#include "tactile/preprocessor.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

std::vector<float> read_float_bin(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        throw std::runtime_error("Failed to open binary file: " + path.string());
    }
    const std::streamsize bytes = ifs.tellg();
    if (bytes <= 0 || (bytes % static_cast<std::streamsize>(sizeof(float))) != 0) {
        throw std::runtime_error("Invalid float binary file: " + path.string());
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<float> buf(static_cast<std::size_t>(bytes) / sizeof(float));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), bytes)) {
        throw std::runtime_error("Failed to read float binary file: " + path.string());
    }
    return buf;
}

double get_peak_rss_mb() {
    struct rusage usage {};
    if (getrusage(RUSAGE_SELF, &usage) == 0) {
        // On Linux, ru_maxrss is in kilobytes.
        return static_cast<double>(usage.ru_maxrss) / 1024.0;
    }
    return 0.0;
}

double percentile(const std::vector<double>& sorted_vals, double p) {
    if (sorted_vals.empty()) {
        return 0.0;
    }
    const double idx = (p / 100.0) * static_cast<double>(sorted_vals.size() - 1);
    const std::size_t lo = static_cast<std::size_t>(std::floor(idx));
    const std::size_t hi = std::min(lo + 1, sorted_vals.size() - 1);
    const double frac = idx - static_cast<double>(lo);
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac;
}

// Holds pre-loaded offline FBG tactile waveforms in RAM for zero-I/O stream replay.
struct SensorStreamDataset {
    std::size_t num_samples = 0;
    std::size_t frames = 0;
    std::vector<std::vector<float>> raw_xs;
    std::vector<std::vector<float>> raw_xv;
    std::vector<int> ref_joint_class;

    static SensorStreamDataset load(const std::filesystem::path& golden_dir,
                                    const tactile::ChannelStats& stats,
                                    const tactile::SignalPreprocessor& prep,
                                    const tactile::InferenceEngine& engine,
                                    std::size_t target_frames) {
        const auto all_xs = read_float_bin(golden_dir / "raw_xs.bin");
        const auto all_xv = read_float_bin(golden_dir / "raw_xv.bin");

        const std::size_t C = static_cast<std::size_t>(stats.num_channels);
        const std::size_t full_T = static_cast<std::size_t>(stats.default_frames);
        const std::size_t L = static_cast<std::size_t>(stats.vib_len);
        if (target_frames == 0 || target_frames > full_T) {
            throw std::invalid_argument("Requested frames out of range for dataset");
        }

        const std::size_t full_xs_step = C * full_T;
        const std::size_t full_xv_step = full_xs_step * L;
        const std::size_t N = all_xs.size() / full_xs_step;

        SensorStreamDataset ds;
        ds.num_samples = N;
        ds.frames = target_frames;
        ds.raw_xs.resize(N);
        ds.raw_xv.resize(N);
        ds.ref_joint_class.resize(N);

        const std::size_t xs_step = C * target_frames;
        const std::size_t xv_step = xs_step * L;
        std::vector<float> norm_xs(xs_step);
        std::vector<float> norm_xv(xv_step);

        for (std::size_t i = 0; i < N; ++i) {
            ds.raw_xs[i].resize(xs_step);
            ds.raw_xv[i].resize(xv_step);
            for (std::size_t c = 0; c < C; ++c) {
                const std::size_t src_xs = i * full_xs_step + c * full_T;
                std::copy_n(all_xs.data() + src_xs, target_frames, ds.raw_xs[i].data() + c * target_frames);

                const std::size_t src_xv = i * full_xv_step + c * full_T * L;
                std::copy_n(all_xv.data() + src_xv, target_frames * L, ds.raw_xv[i].data() + c * target_frames * L);
            }

            // Record exact single-sample reference class for per-request correctness checks.
            prep.normalize_stress(ds.raw_xs[i].data(), norm_xs.data(), 1, target_frames);
            prep.normalize_vib(ds.raw_xv[i].data(), norm_xv.data(), 1, target_frames, L);
            const auto pred = engine.predict_one(norm_xs.data(), norm_xv.data(), target_frames);
            ds.ref_joint_class[i] = pred.joint_class;
        }
        return ds;
    }
};

struct BenchSummary {
    std::string label;
    std::size_t total_samples = 0;
    double throughput_sps = 0.0;
    double avg_ms = 0.0;
    double p50_ms = 0.0;
    double p95_ms = 0.0;
    double p99_ms = 0.0;
    double avg_batch = 1.0;
    double avg_wait_ms = 0.0;
    std::size_t mismatches = 0;
};

BenchSummary run_single_thread_baseline(const SensorStreamDataset& ds,
                                        const tactile::SignalPreprocessor& prep,
                                        const tactile::InferenceEngine& engine,
                                        std::size_t warmup_iters,
                                        std::size_t total_iters) {
    const std::size_t C = static_cast<std::size_t>(prep.stats().num_channels);
    const std::size_t L = static_cast<std::size_t>(prep.stats().vib_len);
    std::vector<float> norm_xs(C * ds.frames);
    std::vector<float> norm_xv(C * ds.frames * L);

    // Warmup
    for (std::size_t i = 0; i < warmup_iters; ++i) {
        const std::size_t idx = i % ds.num_samples;
        prep.normalize_stress(ds.raw_xs[idx].data(), norm_xs.data(), 1, ds.frames);
        prep.normalize_vib(ds.raw_xv[idx].data(), norm_xv.data(), 1, ds.frames, L);
        (void)engine.predict_one(norm_xs.data(), norm_xv.data(), ds.frames);
    }

    std::vector<double> latencies_ms;
    latencies_ms.reserve(total_iters);
    std::size_t mismatches = 0;

    const auto wall_start = Clock::now();
    for (std::size_t i = 0; i < total_iters; ++i) {
        const std::size_t idx = i % ds.num_samples;
        const auto t0 = Clock::now();
        prep.normalize_stress(ds.raw_xs[idx].data(), norm_xs.data(), 1, ds.frames);
        prep.normalize_vib(ds.raw_xv[idx].data(), norm_xv.data(), 1, ds.frames, L);
        const auto pred = engine.predict_one(norm_xs.data(), norm_xv.data(), ds.frames);
        const auto t1 = Clock::now();

        latencies_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        if (pred.joint_class != ds.ref_joint_class[idx]) {
            ++mismatches;
        }
    }
    const auto wall_end = Clock::now();
    const double wall_sec = std::chrono::duration<double>(wall_end - wall_start).count();

    std::sort(latencies_ms.begin(), latencies_ms.end());
    const double avg =
        std::accumulate(latencies_ms.begin(), latencies_ms.end(), 0.0) / static_cast<double>(latencies_ms.size());

    BenchSummary s;
    s.label = "C++ Single (1T, B=1)";
    s.total_samples = total_iters;
    s.throughput_sps = static_cast<double>(total_iters) / wall_sec;
    s.avg_ms = avg;
    s.p50_ms = percentile(latencies_ms, 50.0);
    s.p95_ms = percentile(latencies_ms, 95.0);
    s.p99_ms = percentile(latencies_ms, 99.0);
    s.avg_batch = 1.0;
    s.avg_wait_ms = 0.0;
    s.mismatches = mismatches;
    return s;
}

BenchSummary run_dynamic_batch_bench(const std::string& label,
                                     const SensorStreamDataset& ds,
                                     const tactile::SignalPreprocessor& prep,
                                     const tactile::InferenceEngine& engine,
                                     std::size_t num_workers,
                                     std::size_t max_batch_size,
                                     std::size_t max_wait_us,
                                     std::size_t num_clients,
                                     std::size_t warmup_iters,
                                     std::size_t total_iters) {
    tactile::BatchServerConfig cfg;
    cfg.max_batch_size = max_batch_size;
    cfg.max_wait_us = max_wait_us;
    cfg.max_queue_size = std::max<std::size_t>(num_clients * 4, 128);
    cfg.num_workers = num_workers;
    cfg.frames = ds.frames;

    tactile::BatchInferenceServer server(prep, engine, cfg);

    // Warmup phase
    {
        std::vector<std::future<tactile::InferResult>> warm_futs;
        warm_futs.reserve(warmup_iters);
        for (std::size_t i = 0; i < warmup_iters; ++i) {
            const std::size_t idx = i % ds.num_samples;
            warm_futs.push_back(server.submit(ds.raw_xs[idx], ds.raw_xv[idx]));
        }
        for (auto& f : warm_futs) {
            (void)f.get();
        }
    }

    const auto stats_before = server.stats();

    // Closed-loop concurrent client replay: simulates `num_clients` robotic arms continuously streaming.
    std::atomic<std::size_t> next_req{0};
    std::atomic<std::size_t> mismatches{0};
    std::atomic<std::size_t> non_ok{0};
    std::vector<std::vector<double>> per_client_lat(num_clients);
    std::vector<double> per_client_wait_sum(num_clients, 0.0);

    const auto wall_start = Clock::now();
    std::vector<std::thread> clients;
    clients.reserve(num_clients);
    for (std::size_t c = 0; c < num_clients; ++c) {
        clients.emplace_back([&, c]() {
            auto& lats = per_client_lat[c];
            lats.reserve(total_iters / num_clients + 8);
            double wait_sum = 0.0;

            while (true) {
                const std::size_t req_id = next_req.fetch_add(1, std::memory_order_relaxed);
                if (req_id >= total_iters) {
                    break;
                }
                const std::size_t idx = req_id % ds.num_samples;
                const auto t0 = Clock::now();
                auto fut = server.submit(ds.raw_xs[idx], ds.raw_xv[idx]);
                const auto res = fut.get();
                const auto t1 = Clock::now();

                if (res.status != tactile::SubmitStatus::kOk) {
                    non_ok.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                if (res.prediction.joint_class != ds.ref_joint_class[idx]) {
                    mismatches.fetch_add(1, std::memory_order_relaxed);
                }
                lats.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                wait_sum += res.queue_wait_ms;
            }
            per_client_wait_sum[c] = wait_sum;
        });
    }

    for (auto& th : clients) {
        th.join();
    }
    const auto wall_end = Clock::now();
    const double wall_sec = std::chrono::duration<double>(wall_end - wall_start).count();

    const auto stats_after = server.stats();
    server.shutdown();

    if (non_ok.load() > 0) {
        throw std::runtime_error("Unexpected non-OK responses during benchmark: " +
                                 std::to_string(non_ok.load()));
    }

    std::vector<double> all_lats;
    all_lats.reserve(total_iters);
    double total_wait_ms = 0.0;
    for (std::size_t c = 0; c < num_clients; ++c) {
        all_lats.insert(all_lats.end(), per_client_lat[c].begin(), per_client_lat[c].end());
        total_wait_ms += per_client_wait_sum[c];
    }
    std::sort(all_lats.begin(), all_lats.end());

    const std::uint64_t delta_batches = stats_after.batches_executed - stats_before.batches_executed;
    const std::uint64_t delta_items = stats_after.total_batch_items - stats_before.total_batch_items;

    BenchSummary s;
    s.label = label;
    s.total_samples = all_lats.size();
    s.throughput_sps = static_cast<double>(all_lats.size()) / wall_sec;
    s.avg_ms = std::accumulate(all_lats.begin(), all_lats.end(), 0.0) / static_cast<double>(all_lats.size());
    s.p50_ms = percentile(all_lats, 50.0);
    s.p95_ms = percentile(all_lats, 95.0);
    s.p99_ms = percentile(all_lats, 99.0);
    s.avg_batch = delta_batches == 0 ? 0.0 : static_cast<double>(delta_items) / static_cast<double>(delta_batches);
    s.avg_wait_ms = total_wait_ms / static_cast<double>(all_lats.size());
    s.mismatches = mismatches.load();
    return s;
}

void print_table(const std::vector<BenchSummary>& rows) {
    const double base_sps = rows.empty() ? 1.0 : rows[0].throughput_sps;

    std::cout << "\n";
    std::cout << std::left << std::setw(34) << "Mode"
              << std::right << std::setw(11) << "Thru(s/s)"
              << std::setw(9) << "Speedup"
              << std::setw(9) << "Avg(ms)"
              << std::setw(9) << "P50(ms)"
              << std::setw(9) << "P95(ms)"
              << std::setw(9) << "P99(ms)"
              << std::setw(9) << "AvgB"
              << std::setw(10) << "Wait(ms)"
              << std::setw(7) << "Err" << "\n";
    std::cout << std::string(116, '-') << "\n";

    for (const auto& r : rows) {
        std::cout << std::left << std::setw(34) << r.label
                  << std::right << std::fixed
                  << std::setw(11) << std::setprecision(1) << r.throughput_sps
                  << std::setw(8) << std::setprecision(2) << (r.throughput_sps / base_sps) << "x"
                  << std::setw(9) << std::setprecision(2) << r.avg_ms
                  << std::setw(9) << std::setprecision(2) << r.p50_ms
                  << std::setw(9) << std::setprecision(2) << r.p95_ms
                  << std::setw(9) << std::setprecision(2) << r.p99_ms
                  << std::setw(9) << std::setprecision(2) << r.avg_batch
                  << std::setw(10) << std::setprecision(2) << r.avg_wait_ms
                  << std::setw(7) << r.mismatches << "\n";
    }
    std::cout << std::string(116, '-') << "\n";
    std::cout << "Peak RSS: " << std::fixed << std::setprecision(1) << get_peak_rss_mb() << " MB\n";
}

}  // namespace

int main(int argc, char** argv) {
    const std::filesystem::path root(TACTILE_PROJECT_ROOT);
    std::filesystem::path model_path = root / "local_assets" / "foh_gru.onnx";
    std::filesystem::path stats_path = root / "local_assets" / "foh_gru_stats.json";
    std::filesystem::path golden_dir = root / "local_assets" / "foh_gru_golden";
    if (!std::filesystem::exists(model_path)) {
        model_path = root / "assets" / "demo_tactile.onnx";
        stats_path = root / "assets" / "demo_stats.json";
        golden_dir = root / "assets" / "demo_golden";
    }
    std::size_t total_samples = 400;
    std::size_t warmup_samples = 32;
    std::size_t frames_override = 0;
    int ort_threads = 1;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next_val = [&]() -> std::string {
            if (i + 1 >= argc) {
                throw std::invalid_argument("Missing value for argument: " + arg);
            }
            return argv[++i];
        };
        if (arg == "--model") {
            model_path = next_val();
        } else if (arg == "--stats") {
            stats_path = next_val();
        } else if (arg == "--golden_dir") {
            golden_dir = next_val();
        } else if (arg == "--samples") {
            total_samples = std::stoull(next_val());
        } else if (arg == "--warmup") {
            warmup_samples = std::stoull(next_val());
        } else if (arg == "--frames") {
            frames_override = std::stoull(next_val());
        } else if (arg == "--ort_threads") {
            ort_threads = std::stoi(next_val());
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "Usage: tactile_bench [--model PATH] [--stats PATH] [--golden_dir DIR]\n"
                      << "                     [--samples N] [--warmup N] [--frames T] [--ort_threads K]\n";
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            return 1;
        }
    }

    const tactile::ChannelStats st = tactile::load_stats_json(stats_path.string());
    const std::size_t target_frames =
        frames_override == 0 ? static_cast<std::size_t>(st.default_frames) : frames_override;

    tactile::SignalPreprocessor prep(st);
    tactile::EngineConfig eng_cfg;
    eng_cfg.model_path = model_path.string();
    eng_cfg.intra_op_threads = ort_threads;
    eng_cfg.inter_op_threads = 1;
    eng_cfg.num_channels = st.num_channels;
    eng_cfg.vib_len = st.vib_len;
    eng_cfg.num_hardness = st.num_hardness;
    eng_cfg.num_height = st.num_height;
    eng_cfg.max_batch_size = 64;

    tactile::InferenceEngine engine(eng_cfg);
    const auto ds = SensorStreamDataset::load(golden_dir, st, prep, engine, target_frames);

    std::cout << "=== tactile-infer Offline Sensor Stream Replay Benchmark ===\n";
    std::cout << "Model: " << model_path.filename().string()
              << " | Shape: C=" << st.num_channels << ", T=" << target_frames << ", L=" << st.vib_len
              << " | ORT intra_threads=" << ort_threads
              << " | Samples/run=" << total_samples
              << " | HW threads=" << std::thread::hardware_concurrency() << "\n";

    std::vector<BenchSummary> rows;
    rows.push_back(run_single_thread_baseline(ds, prep, engine, warmup_samples, total_samples));
    rows.push_back(run_dynamic_batch_bench(
        "DynBatch (W=1, B=8,  1ms, C=16)", ds, prep, engine, 1, 8, 1000, 16, warmup_samples, total_samples));
    rows.push_back(run_dynamic_batch_bench(
        "DynBatch (W=2, B=4, 0.5ms, C=16)", ds, prep, engine, 2, 4, 500, 16, warmup_samples, total_samples));
    rows.push_back(run_dynamic_batch_bench(
        "DynBatch (W=2, B=8,  1ms, C=16)", ds, prep, engine, 2, 8, 1000, 16, warmup_samples, total_samples));
    rows.push_back(run_dynamic_batch_bench(
        "DynBatch (W=4, B=4, 0.5ms, C=32)", ds, prep, engine, 4, 4, 500, 32, warmup_samples, total_samples));
    rows.push_back(run_dynamic_batch_bench(
        "DynBatch (W=4, B=8,  1ms, C=32)", ds, prep, engine, 4, 8, 1000, 32, warmup_samples, total_samples));
    rows.push_back(run_dynamic_batch_bench(
        "DynBatch (W=4, B=16, 1.5ms, C=32)", ds, prep, engine, 4, 16, 1500, 32, warmup_samples, total_samples));

    print_table(rows);

    for (const auto& r : rows) {
        if (r.mismatches > 0) {
            std::cerr << "[FAIL] Correctness mismatch detected in " << r.label << "\n";
            return 2;
        }
    }
    return 0;
}
