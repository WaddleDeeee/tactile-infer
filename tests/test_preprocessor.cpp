#include "tactile/preprocessor.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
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
    if (bytes <= 0 || (bytes % static_cast<std::streamsize>(sizeof(float))) != 0) {
        throw std::runtime_error("Invalid binary file size: " + path.string());
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<float> buf(static_cast<std::size_t>(bytes) / sizeof(float));
    if (!ifs.read(reinterpret_cast<char*>(buf.data()), bytes)) {
        throw std::runtime_error("Failed to read binary fixture: " + path.string());
    }
    return buf;
}

tactile::ChannelStats make_toy_stats() {
    tactile::ChannelStats st;
    st.num_channels = 2;
    st.default_frames = 3;
    st.vib_len = 2;
    st.num_hardness = 4;
    st.num_height = 5;
    st.s_mu = {1.0f, 10.0f};
    st.s_sd = {2.0f, 5.0f};
    st.v_mu = {-1.0f, 4.0f};
    st.v_sd = {0.5f, 2.0f};
    return st;
}

}  // namespace

TEST(SignalPreprocessorTest, SyntheticExactValues) {
    tactile::SignalPreprocessor prep(make_toy_stats());

    // B=1, C=2, T=3
    const std::vector<float> raw_xs = {
        1.0f, 3.0f, 5.0f,    // channel 0: (x - 1) / 2 -> 0, 1, 2
        10.0f, 15.0f, 20.0f  // channel 1: (x - 10) / 5 -> 0, 1, 2
    };
    std::vector<float> out_xs(raw_xs.size(), 0.0f);
    prep.normalize_stress(raw_xs.data(), out_xs.data(), /*batch_size=*/1, /*frames=*/3);

    const std::vector<float> expected_xs = {0.0f, 1.0f, 2.0f, 0.0f, 1.0f, 2.0f};
    for (std::size_t i = 0; i < expected_xs.size(); ++i) {
        EXPECT_NEAR(out_xs[i], expected_xs[i], 1e-6f);
    }

    // B=1, C=2, T=2, L=2 -> 4 floats per channel
    const std::vector<float> raw_xv = {
        -1.0f, -0.5f, 0.0f, 1.0f,  // channel 0: (x - (-1)) / 0.5 -> 0, 1, 2, 4
        4.0f,  6.0f,  8.0f, 2.0f   // channel 1: (x - 4) / 2      -> 0, 1, 2, -1
    };
    std::vector<float> out_xv(raw_xv.size(), 0.0f);
    prep.normalize_vib(raw_xv.data(), out_xv.data(), /*batch_size=*/1, /*frames=*/2, /*vib_len=*/2);

    const std::vector<float> expected_xv = {0.0f, 1.0f, 2.0f, 4.0f, 0.0f, 1.0f, 2.0f, -1.0f};
    for (std::size_t i = 0; i < expected_xv.size(); ++i) {
        EXPECT_NEAR(out_xv[i], expected_xv[i], 1e-6f);
    }
}

TEST(SignalPreprocessorTest, InPlaceNormalization) {
    tactile::SignalPreprocessor prep(make_toy_stats());
    std::vector<float> buf = {3.0f, 5.0f, 15.0f, 20.0f};  // B=1, C=2, T=2
    prep.normalize_stress(buf.data(), buf.data(), /*batch_size=*/1, /*frames=*/2);

    EXPECT_NEAR(buf[0], 1.0f, 1e-6f);
    EXPECT_NEAR(buf[1], 2.0f, 1e-6f);
    EXPECT_NEAR(buf[2], 1.0f, 1e-6f);
    EXPECT_NEAR(buf[3], 2.0f, 1e-6f);
}

TEST(SignalPreprocessorTest, RejectsInvalidInputs) {
    auto bad_stats = make_toy_stats();
    bad_stats.s_sd[0] = 0.0f;
    EXPECT_THROW(tactile::SignalPreprocessor{bad_stats}, std::invalid_argument);

    tactile::SignalPreprocessor prep(make_toy_stats());
    std::vector<float> buf(4, 0.0f);
    EXPECT_THROW(prep.normalize_stress(nullptr, buf.data(), 1, 2), std::invalid_argument);
    EXPECT_THROW(prep.normalize_stress(buf.data(), buf.data(), 0, 2), std::invalid_argument);
    EXPECT_THROW(prep.normalize_vib(buf.data(), buf.data(), 1, 2, 0), std::invalid_argument);
}

TEST(SignalPreprocessorTest, PublicDemoMatchesPythonGolden) {
    const std::filesystem::path root(TACTILE_PROJECT_ROOT);
    const auto stats_path = root / "assets" / "demo_stats.json";
    const auto golden_dir = root / "assets" / "demo_golden";

    const tactile::ChannelStats st = tactile::load_stats_json(stats_path.string());
    const std::vector<float> raw_xs = read_float_binary(golden_dir / "raw_xs.bin");
    const std::vector<float> ref_xs = read_float_binary(golden_dir / "norm_xs.bin");
    const std::vector<float> raw_xv = read_float_binary(golden_dir / "raw_xv.bin");
    const std::vector<float> ref_xv = read_float_binary(golden_dir / "norm_xv.bin");

    const std::size_t single_xs = static_cast<std::size_t>(st.num_channels * st.default_frames);
    const std::size_t batch_size = raw_xs.size() / single_xs;
    ASSERT_GE(batch_size, 4u);

    tactile::SignalPreprocessor prep(st);
    std::vector<float> out_xs(raw_xs.size(), 0.0f);
    std::vector<float> out_xv(raw_xv.size(), 0.0f);
    prep.normalize_stress(raw_xs.data(), out_xs.data(), batch_size, st.default_frames);
    prep.normalize_vib(raw_xv.data(), out_xv.data(), batch_size, st.default_frames, st.vib_len);

    for (std::size_t i = 0; i < out_xs.size(); ++i) {
        EXPECT_NEAR(out_xs[i], ref_xs[i], 1e-6f);
    }
    for (std::size_t i = 0; i < out_xv.size(); ++i) {
        EXPECT_NEAR(out_xv[i], ref_xv[i], 1e-6f);
    }
}

TEST(SignalPreprocessorTest, MatchesPythonGoldenSamples) {
    const std::filesystem::path root(TACTILE_PROJECT_ROOT);
    const auto stats_path = root / "local_assets" / "foh_gru_stats.json";
    const auto golden_dir = root / "local_assets" / "foh_gru_golden";

    if (!std::filesystem::exists(stats_path) || !std::filesystem::exists(golden_dir)) {
        GTEST_SKIP() << "Confidential local_assets not present; skipping real-sample parity test.";
    }

    const tactile::ChannelStats st = tactile::load_stats_json(stats_path.string());
    ASSERT_EQ(st.num_channels, 3);
    ASSERT_EQ(st.default_frames, 50);
    ASSERT_EQ(st.vib_len, 150);

    const std::vector<float> raw_xs = read_float_binary(golden_dir / "raw_xs.bin");
    const std::vector<float> ref_xs = read_float_binary(golden_dir / "norm_xs.bin");
    const std::vector<float> raw_xv = read_float_binary(golden_dir / "raw_xv.bin");
    const std::vector<float> ref_xv = read_float_binary(golden_dir / "norm_xv.bin");

    ASSERT_EQ(raw_xs.size(), ref_xs.size());
    ASSERT_EQ(raw_xv.size(), ref_xv.size());

    const std::size_t single_xs = static_cast<std::size_t>(st.num_channels * st.default_frames);
    const std::size_t batch_size = raw_xs.size() / single_xs;
    ASSERT_GT(batch_size, 0u);
    ASSERT_EQ(raw_xv.size(), batch_size * single_xs * static_cast<std::size_t>(st.vib_len));

    tactile::SignalPreprocessor prep(st);
    std::vector<float> out_xs(raw_xs.size(), 0.0f);
    std::vector<float> out_xv(raw_xv.size(), 0.0f);

    prep.normalize_stress(raw_xs.data(), out_xs.data(), batch_size, st.default_frames);
    prep.normalize_vib(raw_xv.data(), out_xv.data(), batch_size, st.default_frames, st.vib_len);

    float max_diff_xs = 0.0f;
    for (std::size_t i = 0; i < out_xs.size(); ++i) {
        max_diff_xs = std::max(max_diff_xs, std::fabs(out_xs[i] - ref_xs[i]));
    }
    float max_diff_xv = 0.0f;
    for (std::size_t i = 0; i < out_xv.size(); ++i) {
        max_diff_xv = std::max(max_diff_xv, std::fabs(out_xv[i] - ref_xv[i]));
    }

    RecordProperty("max_abs_diff_xs", std::to_string(max_diff_xs));
    RecordProperty("max_abs_diff_xv", std::to_string(max_diff_xv));
    EXPECT_LT(max_diff_xs, 1e-6f);
    EXPECT_LT(max_diff_xv, 1e-6f);
}
