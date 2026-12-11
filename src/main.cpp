#include "tactile/inference_engine.h"
#include "tactile/preprocessor.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {

std::vector<float> load_bin(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    const std::streamsize bytes = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::vector<float> buf(static_cast<std::size_t>(bytes) / sizeof(float));
    ifs.read(reinterpret_cast<char*>(buf.data()), bytes);
    return buf;
}

}  // namespace

int main() {
    std::cout << "[tactile-infer] ONNX Runtime C++ SDK version: "
              << OrtGetApiBase()->GetVersionString() << "\n";

    const std::filesystem::path root(TACTILE_PROJECT_ROOT);
    auto model_path = root / "local_assets" / "foh_gru.onnx";
    auto stats_path = root / "local_assets" / "foh_gru_stats.json";
    auto golden_dir = root / "local_assets" / "foh_gru_golden";
    std::string tag = "FOH-GRU (local)";

    if (!std::filesystem::exists(model_path)) {
        model_path = root / "assets" / "demo_tactile.onnx";
        stats_path = root / "assets" / "demo_stats.json";
        golden_dir = root / "assets" / "demo_golden";
        tag = "Public Stub Demo";
    }
    if (!std::filesystem::exists(model_path)) {
        std::cout << "[tactile-infer] No ONNX assets found. Engine ready.\n";
        return 0;
    }

    // 1. Load channel normalization stats and initialize preprocessor
    const tactile::ChannelStats st = tactile::load_stats_json(stats_path.string());
    tactile::SignalPreprocessor preprocessor(st);

    // 2. Load ONNX model into RAII InferenceEngine and warm up
    tactile::EngineConfig cfg;
    cfg.model_path = model_path.string();
    cfg.num_channels = st.num_channels;
    cfg.vib_len = st.vib_len;
    cfg.num_hardness = st.num_hardness;
    cfg.num_height = st.num_height;

    tactile::InferenceEngine engine(cfg);
    engine.warmup(/*batch_size=*/1, /*frames=*/st.default_frames);

    // 3. Run end-to-end C++ inference on up to 5 samples
    const auto raw_xs = load_bin(golden_dir / "raw_xs.bin");
    const auto raw_xv = load_bin(golden_dir / "raw_xv.bin");
    const std::size_t xs_step = static_cast<std::size_t>(st.num_channels * st.default_frames);
    const std::size_t xv_step = xs_step * static_cast<std::size_t>(st.vib_len);
    const std::size_t demo_count = std::min<std::size_t>(5, raw_xs.size() / xs_step);

    std::vector<float> norm_xs(xs_step);
    std::vector<float> norm_xv(xv_step);
    static constexpr std::array<int, 4> kHardnessShoreA = {30, 50, 70, 90};

    std::cout << "\n--- C++ End-to-End FBG Tactile Inference Demo (" << tag << ") ---\n";
    for (std::size_t i = 0; i < demo_count; ++i) {
        const auto t0 = std::chrono::steady_clock::now();

        preprocessor.normalize_stress(raw_xs.data() + i * xs_step, norm_xs.data(), 1, st.default_frames);
        preprocessor.normalize_vib(raw_xv.data() + i * xv_step, norm_xv.data(), 1, st.default_frames, st.vib_len);
        const tactile::Prediction pred = engine.predict_one(norm_xs.data(), norm_xv.data(), st.default_frames);

        const auto t1 = std::chrono::steady_clock::now();
        const double elapsed_ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();

        std::cout << "Sample #" << i
                  << " | Hardness: " << kHardnessShoreA[static_cast<std::size_t>(pred.hardness_class)]
                  << " (cls " << pred.hardness_class << ")"
                  << " | Height cls: " << pred.height_class
                  << " | Joint cls: " << std::setw(2) << pred.joint_class
                  << " | Confidence: " << std::fixed << std::setprecision(2) << (pred.confidence * 100.0f) << "%"
                  << " | Latency: " << std::setprecision(3) << elapsed_ms << " ms\n";
    }

    return 0;
}
