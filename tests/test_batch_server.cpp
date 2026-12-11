#include "tactile/batch_server.h"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

namespace {

std::vector<float> read_bin(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        throw std::runtime_error("Failed to open binary file: " + path.string());
    }
    const std::streamsize bytes = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::vector<float> buf(static_cast<std::size_t>(bytes) / sizeof(float));
    ifs.read(reinterpret_cast<char*>(buf.data()), bytes);
    return buf;
}

class BatchServerFixture : public ::testing::Test {
protected:
    void SetUp() override {
        const std::filesystem::path root(TACTILE_PROJECT_ROOT);
        auto model_path = root / "local_assets" / "foh_gru.onnx";
        auto stats_path = root / "local_assets" / "foh_gru_stats.json";
        auto golden_dir = root / "local_assets" / "foh_gru_golden";

        // Fall back to sanitized public demo assets in open-source / CI environments.
        if (!std::filesystem::exists(model_path) || !std::filesystem::exists(stats_path) ||
            !std::filesystem::exists(golden_dir)) {
            model_path = root / "assets" / "demo_tactile.onnx";
            stats_path = root / "assets" / "demo_stats.json";
            golden_dir = root / "assets" / "demo_golden";
        }
        ASSERT_TRUE(std::filesystem::exists(model_path)) << "Missing ONNX model: " << model_path;

        stats_ = tactile::load_stats_json(stats_path.string());
        preprocessor_ = std::make_unique<tactile::SignalPreprocessor>(stats_);

        tactile::EngineConfig eng_cfg;
        eng_cfg.model_path = model_path.string();
        eng_cfg.intra_op_threads = 1;
        eng_cfg.inter_op_threads = 1;
        eng_cfg.num_channels = stats_.num_channels;
        eng_cfg.vib_len = stats_.vib_len;
        eng_cfg.num_hardness = stats_.num_hardness;
        eng_cfg.num_height = stats_.num_height;
        eng_cfg.max_batch_size = 32;

        engine_ = std::make_unique<tactile::InferenceEngine>(eng_cfg);
        engine_->warmup(1, stats_.default_frames, 2);

        raw_xs_all_ = read_bin(golden_dir / "raw_xs.bin");
        raw_xv_all_ = read_bin(golden_dir / "raw_xv.bin");
        xs_step_ = static_cast<std::size_t>(stats_.num_channels * stats_.default_frames);
        xv_step_ = xs_step_ * static_cast<std::size_t>(stats_.vib_len);
        num_samples_ = raw_xs_all_.size() / xs_step_;
        ASSERT_GE(num_samples_, 4u);

        // Compute direct reference predictions for all 16 samples
        std::vector<float> norm_xs(raw_xs_all_.size());
        std::vector<float> norm_xv(raw_xv_all_.size());
        preprocessor_->normalize_stress(raw_xs_all_.data(), norm_xs.data(), num_samples_, stats_.default_frames);
        preprocessor_->normalize_vib(raw_xv_all_.data(), norm_xv.data(), num_samples_, stats_.default_frames, stats_.vib_len);
        ref_preds_ = engine_->predict_batch(norm_xs.data(), norm_xv.data(), num_samples_, stats_.default_frames);
    }

    std::vector<float> sample_xs(std::size_t idx) const {
        const std::size_t offset = (idx % num_samples_) * xs_step_;
        return std::vector<float>(raw_xs_all_.begin() + offset, raw_xs_all_.begin() + offset + xs_step_);
    }

    std::vector<float> sample_xv(std::size_t idx) const {
        const std::size_t offset = (idx % num_samples_) * xv_step_;
        return std::vector<float>(raw_xv_all_.begin() + offset, raw_xv_all_.begin() + offset + xv_step_);
    }

    tactile::ChannelStats stats_;
    std::unique_ptr<tactile::SignalPreprocessor> preprocessor_;
    std::unique_ptr<tactile::InferenceEngine> engine_;
    std::vector<float> raw_xs_all_;
    std::vector<float> raw_xv_all_;
    std::size_t xs_step_ = 0;
    std::size_t xv_step_ = 0;
    std::size_t num_samples_ = 0;
    std::vector<tactile::Prediction> ref_preds_;
};

}  // namespace

TEST_F(BatchServerFixture, SingleRequestFlushesOnTimeout) {
    tactile::BatchServerConfig cfg;
    cfg.max_batch_size = 8;
    cfg.max_wait_us = 2000;  // 2 ms timeout
    cfg.max_queue_size = 32;
    cfg.num_workers = 1;
    cfg.frames = stats_.default_frames;

    tactile::BatchInferenceServer server(*preprocessor_, *engine_, cfg);

    auto fut = server.submit(sample_xs(3), sample_xv(3));
    const auto res = fut.get();

    EXPECT_EQ(res.status, tactile::SubmitStatus::kOk);
    EXPECT_EQ(res.prediction.joint_class, ref_preds_[3].joint_class);
    EXPECT_NEAR(res.prediction.confidence, ref_preds_[3].confidence, 1e-5f);
    EXPECT_GE(res.queue_wait_ms, 1.0);  // Waited near timeout window before flushing

    const auto st = server.stats();
    EXPECT_EQ(st.completed, 1u);
    EXPECT_EQ(st.batches_executed, 1u);
}

TEST_F(BatchServerFixture, ConcurrentDynamicBatchingMatchesExactReferences) {
    tactile::BatchServerConfig cfg;
    cfg.max_batch_size = 8;
    cfg.max_wait_us = 2000;
    cfg.max_queue_size = 128;
    cfg.num_workers = 2;
    cfg.frames = stats_.default_frames;

    tactile::BatchInferenceServer server(*preprocessor_, *engine_, cfg);

    constexpr std::size_t kThreads = 8;
    constexpr std::size_t kPerThread = 8;  // 64 total concurrent requests
    std::atomic<std::size_t> mismatches{0};
    std::atomic<std::size_t> successes{0};

    std::vector<std::thread> clients;
    clients.reserve(kThreads);
    for (std::size_t t = 0; t < kThreads; ++t) {
        clients.emplace_back([&, t]() {
            std::vector<std::pair<std::size_t, std::future<tactile::InferResult>>> futs;
            futs.reserve(kPerThread);
            for (std::size_t k = 0; k < kPerThread; ++k) {
                const std::size_t idx = (t * kPerThread + k) % num_samples_;
                futs.emplace_back(idx, server.submit(sample_xs(idx), sample_xv(idx)));
            }
            for (auto& [idx, fut] : futs) {
                const auto res = fut.get();
                if (res.status != tactile::SubmitStatus::kOk ||
                    res.prediction.joint_class != ref_preds_[idx].joint_class ||
                    res.prediction.hardness_class != ref_preds_[idx].hardness_class ||
                    res.prediction.height_class != ref_preds_[idx].height_class) {
                    mismatches.fetch_add(1);
                } else {
                    successes.fetch_add(1);
                }
            }
        });
    }

    for (auto& th : clients) {
        th.join();
    }

    EXPECT_EQ(mismatches.load(), 0u);
    EXPECT_EQ(successes.load(), kThreads * kPerThread);

    const auto st = server.stats();
    EXPECT_EQ(st.completed, kThreads * kPerThread);
    // Verify genuine batching actually occurred (avg batch size > 1)
    EXPECT_LT(st.batches_executed, kThreads * kPerThread);
    EXPECT_GT(st.avg_batch_size(), 1.5);
}

TEST_F(BatchServerFixture, BoundedQueueAppliesBackpressure) {
    tactile::BatchServerConfig cfg;
    cfg.max_batch_size = 4;
    cfg.max_wait_us = 5000;
    cfg.max_queue_size = 2;  // Very tight queue cap to trigger backpressure deterministically
    cfg.num_workers = 1;
    cfg.frames = stats_.default_frames;

    tactile::BatchInferenceServer server(*preprocessor_, *engine_, cfg);

    std::vector<std::future<tactile::InferResult>> futs;
    futs.reserve(40);
    for (std::size_t i = 0; i < 40; ++i) {
        futs.push_back(server.submit(sample_xs(i), sample_xv(i)));
    }

    std::size_t ok_count = 0;
    std::size_t full_count = 0;
    for (auto& fut : futs) {
        const auto res = fut.get();
        if (res.status == tactile::SubmitStatus::kOk) {
            ++ok_count;
        } else if (res.status == tactile::SubmitStatus::kQueueFull) {
            ++full_count;
        }
    }

    EXPECT_GT(ok_count, 0u);
    EXPECT_GT(full_count, 0u);
    EXPECT_EQ(ok_count + full_count, 40u);
    EXPECT_EQ(server.stats().rejected_full, full_count);
}

TEST_F(BatchServerFixture, RejectsInvalidInputWithoutBreakingServer) {
    tactile::BatchServerConfig cfg;
    cfg.max_batch_size = 4;
    cfg.max_wait_us = 1000;
    cfg.max_queue_size = 16;
    cfg.num_workers = 1;
    cfg.frames = stats_.default_frames;

    tactile::BatchInferenceServer server(*preprocessor_, *engine_, cfg);

    // Malformed sizes
    auto bad_fut = server.submit({1.0f, 2.0f}, {3.0f});
    EXPECT_EQ(bad_fut.get().status, tactile::SubmitStatus::kInvalidInput);
    EXPECT_EQ(server.stats().rejected_invalid, 1u);

    // Server remains healthy afterwards
    auto good_fut = server.submit(sample_xs(0), sample_xv(0));
    const auto res = good_fut.get();
    EXPECT_EQ(res.status, tactile::SubmitStatus::kOk);
    EXPECT_EQ(res.prediction.joint_class, ref_preds_[0].joint_class);
}

TEST_F(BatchServerFixture, GracefulShutdownDrainsAcceptedAndRejectsNew) {
    tactile::BatchServerConfig cfg;
    cfg.max_batch_size = 8;
    cfg.max_wait_us = 5000;
    cfg.max_queue_size = 32;
    cfg.num_workers = 2;
    cfg.frames = stats_.default_frames;

    tactile::BatchInferenceServer server(*preprocessor_, *engine_, cfg);

    std::vector<std::future<tactile::InferResult>> accepted;
    for (std::size_t i = 0; i < 12; ++i) {
        accepted.push_back(server.submit(sample_xs(i), sample_xv(i)));
    }

    // Immediately initiate shutdown while requests are still queued/in-flight
    server.shutdown();
    server.shutdown();  // Idempotent double shutdown must not deadlock or crash

    for (std::size_t i = 0; i < accepted.size(); ++i) {
        const auto res = accepted[i].get();
        EXPECT_EQ(res.status, tactile::SubmitStatus::kOk);
        EXPECT_EQ(res.prediction.joint_class, ref_preds_[i % num_samples_].joint_class);
    }

    // Subsequent submissions after shutdown must fail cleanly
    auto late_fut = server.submit(sample_xs(0), sample_xv(0));
    EXPECT_EQ(late_fut.get().status, tactile::SubmitStatus::kShuttingDown);
}
