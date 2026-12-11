#include "tactile/inference_engine.h"
#include "tactile/preprocessor.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace {

std::vector<float> read_float_binary(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        throw std::runtime_error("Failed to open binary fixture: " + path.string());
    }
    const std::streamsize bytes = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::vector<float> buf(static_cast<std::size_t>(bytes) / sizeof(float));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), bytes)) {
        throw std::runtime_error("Failed to read binary fixture: " + path.string());
    }
    return buf;
}

}  // namespace

TEST(InferenceEngineTest, RejectsMissingModelFile) {
    tactile::EngineConfig cfg;
    cfg.model_path = "/nonexistent/path/model.onnx";
    EXPECT_THROW(tactile::InferenceEngine{cfg}, std::exception);
}

void verify_model_parity(const std::filesystem::path& model_path,
                         const std::filesystem::path& stats_path,
                         const std::filesystem::path& golden_dir) {
    // 1. Load stats and raw samples
    const tactile::ChannelStats st = tactile::load_stats_json(stats_path.string());
    const std::vector<float> raw_xs = read_float_binary(golden_dir / "raw_xs.bin");
    const std::vector<float> raw_xv = read_float_binary(golden_dir / "raw_xv.bin");
    const std::vector<float> ref_lh = read_float_binary(golden_dir / "pt_lh.bin");
    const std::vector<float> ref_lg = read_float_binary(golden_dir / "pt_lg.bin");
    const std::vector<float> ref_probs = read_float_binary(golden_dir / "pt_probs.bin");

    const std::size_t xs_per_sample = static_cast<std::size_t>(st.num_channels * st.default_frames);
    const std::size_t N = raw_xs.size() / xs_per_sample;
    ASSERT_GE(N, 4u);

    // 2. Run C++ SignalPreprocessor on raw signals
    tactile::SignalPreprocessor prep(st);
    std::vector<float> norm_xs(raw_xs.size());
    std::vector<float> norm_xv(raw_xv.size());
    prep.normalize_stress(raw_xs.data(), norm_xs.data(), N, st.default_frames);
    prep.normalize_vib(raw_xv.data(), norm_xv.data(), N, st.default_frames, st.vib_len);

    // 3. Initialize C++ InferenceEngine and test input validation guards
    tactile::EngineConfig cfg;
    cfg.model_path = model_path.string();
    cfg.num_channels = st.num_channels;
    cfg.vib_len = st.vib_len;
    cfg.num_hardness = st.num_hardness;
    cfg.num_height = st.num_height;
    cfg.max_batch_size = 32;

    tactile::InferenceEngine engine(cfg);
    EXPECT_THROW(engine.predict_batch(nullptr, norm_xv.data(), 1, 50), std::invalid_argument);
    EXPECT_THROW(engine.predict_batch(norm_xs.data(), norm_xv.data(), 0, 50), std::invalid_argument);
    EXPECT_THROW(engine.predict_batch(norm_xs.data(), norm_xv.data(), 33, 50), std::invalid_argument);

    engine.warmup(/*batch_size=*/1, /*frames=*/st.default_frames);

    // 4. Full batch inference parity vs PyTorch golden reference
    const auto batch_preds = engine.predict_batch(norm_xs.data(), norm_xv.data(), N, st.default_frames);
    ASSERT_EQ(batch_preds.size(), N);

    const std::size_t lh_dim = static_cast<std::size_t>(st.num_hardness - 1);
    const std::size_t lg_dim = static_cast<std::size_t>(st.num_height - 1);
    const std::size_t joint_dim = static_cast<std::size_t>(st.num_hardness * st.num_height);

    float max_lh_diff = 0.0f;
    float max_lg_diff = 0.0f;
    float max_prob_diff = 0.0f;

    for (std::size_t i = 0; i < N; ++i) {
        const auto& p = batch_preds[i];
        ASSERT_EQ(p.lh.size(), lh_dim);
        ASSERT_EQ(p.lg.size(), lg_dim);
        ASSERT_EQ(p.joint_probs.size(), joint_dim);

        for (std::size_t j = 0; j < lh_dim; ++j) {
            max_lh_diff = std::max(max_lh_diff, std::fabs(p.lh[j] - ref_lh[i * lh_dim + j]));
        }
        for (std::size_t j = 0; j < lg_dim; ++j) {
            max_lg_diff = std::max(max_lg_diff, std::fabs(p.lg[j] - ref_lg[i * lg_dim + j]));
        }
        for (std::size_t j = 0; j < joint_dim; ++j) {
            max_prob_diff =
                std::max(max_prob_diff, std::fabs(p.joint_probs[j] - ref_probs[i * joint_dim + j]));
        }

        const float* ref_prob_row = ref_probs.data() + i * joint_dim;
        const int ref_class = static_cast<int>(
            std::distance(ref_prob_row, std::max_element(ref_prob_row, ref_prob_row + joint_dim)));
        EXPECT_EQ(p.joint_class, ref_class) << "Class mismatch on sample " << i;
        EXPECT_EQ(p.hardness_class, ref_class / st.num_height);
        EXPECT_EQ(p.height_class, ref_class % st.num_height);
    }

    EXPECT_LT(max_lh_diff, 1e-5f);
    EXPECT_LT(max_lg_diff, 1e-5f);
    EXPECT_LT(max_prob_diff, 1e-6f);

    // 5. Single-sample inference (B = 1) matches batch inference on sample 0
    const auto single_pred = engine.predict_one(norm_xs.data(), norm_xv.data(), st.default_frames);
    EXPECT_EQ(single_pred.joint_class, batch_preds[0].joint_class);
    EXPECT_NEAR(single_pred.confidence, batch_preds[0].confidence, 1e-6f);

    // 6. Dynamic prefix length smoke check (T = 10 and T = 25)
    for (std::size_t t_prefix : {10u, 25u}) {
        std::vector<float> sub_xs(static_cast<std::size_t>(st.num_channels) * t_prefix);
        std::vector<float> sub_xv(static_cast<std::size_t>(st.num_channels) * t_prefix *
                                  static_cast<std::size_t>(st.vib_len));
        for (int c = 0; c < st.num_channels; ++c) {
            const std::size_t src_xs = static_cast<std::size_t>(c * st.default_frames);
            std::copy_n(norm_xs.data() + src_xs, t_prefix, sub_xs.data() + c * t_prefix);

            const std::size_t src_xv = src_xs * static_cast<std::size_t>(st.vib_len);
            const std::size_t copy_len = t_prefix * static_cast<std::size_t>(st.vib_len);
            std::copy_n(norm_xv.data() + src_xv, copy_len, sub_xv.data() + c * copy_len);
        }
        const auto prefix_pred = engine.predict_one(sub_xs.data(), sub_xv.data(), t_prefix);
        const float prob_sum =
            std::accumulate(prefix_pred.joint_probs.begin(), prefix_pred.joint_probs.end(), 0.0f);
        EXPECT_NEAR(prob_sum, 1.0f, 1e-5f);
    }
}

TEST(InferenceEngineTest, PublicDemoModelParity) {
    const std::filesystem::path root(TACTILE_PROJECT_ROOT);
    verify_model_parity(root / "assets" / "demo_tactile.onnx",
                        root / "assets" / "demo_stats.json",
                        root / "assets" / "demo_golden");
}

TEST(InferenceEngineTest, EndToEndParityWithPyTorchGolden) {
    const std::filesystem::path root(TACTILE_PROJECT_ROOT);
    const auto model_path = root / "local_assets" / "foh_gru.onnx";
    const auto stats_path = root / "local_assets" / "foh_gru_stats.json";
    const auto golden_dir = root / "local_assets" / "foh_gru_golden";

    if (!std::filesystem::exists(model_path) || !std::filesystem::exists(stats_path) ||
        !std::filesystem::exists(golden_dir)) {
        GTEST_SKIP() << "Confidential local_assets not present; skipping private real-model parity test.";
    }
    verify_model_parity(model_path, stats_path, golden_dir);
}
