#include "tactile/inference_engine.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace tactile {

namespace {

void validate_config(const EngineConfig& cfg) {
    if (cfg.model_path.empty()) {
        throw std::invalid_argument("EngineConfig: model_path must not be empty");
    }
    if (cfg.intra_op_threads <= 0 || cfg.inter_op_threads <= 0) {
        throw std::invalid_argument("EngineConfig: thread counts must be positive");
    }
    if (cfg.num_channels <= 0 || cfg.vib_len <= 0 || cfg.num_hardness < 2 || cfg.num_height < 2) {
        throw std::invalid_argument("EngineConfig: invalid model dimensions");
    }
    if (cfg.max_batch_size == 0 || cfg.max_frames == 0) {
        throw std::invalid_argument("EngineConfig: max_batch_size and max_frames must be > 0");
    }
}

void compute_softmax(const float* logits, std::size_t n, std::vector<float>& probs) {
    probs.resize(n);
    const float max_val = *std::max_element(logits, logits + n);
    float sum = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
        probs[i] = std::exp(logits[i] - max_val);
        sum += probs[i];
    }
    const float inv_sum = 1.0f / sum;
    for (std::size_t i = 0; i < n; ++i) {
        probs[i] *= inv_sum;
    }
}

}  // namespace

InferenceEngine::InferenceEngine(const EngineConfig& config)
    : config_(config),
      env_(ORT_LOGGING_LEVEL_WARNING, "tactile_infer_engine"),
      memory_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
    validate_config(config_);

    session_options_.SetIntraOpNumThreads(config_.intra_op_threads);
    session_options_.SetInterOpNumThreads(config_.inter_op_threads);
    session_options_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

    // Load ONNX graph once and keep it resident in RAM (RAII handles cleanup).
    session_ = Ort::Session(env_, config_.model_path.c_str(), session_options_);
}

void InferenceEngine::warmup(std::size_t batch_size, std::size_t frames, int iterations) const {
    if (iterations <= 0) {
        return;
    }
    const std::size_t xs_elems =
        batch_size * static_cast<std::size_t>(config_.num_channels) * frames;
    const std::size_t xv_elems = xs_elems * static_cast<std::size_t>(config_.vib_len);
    std::vector<float> dummy_xs(xs_elems, 0.0f);
    std::vector<float> dummy_xv(xv_elems, 0.0f);
    for (int i = 0; i < iterations; ++i) {
        (void)predict_batch(dummy_xs.data(), dummy_xv.data(), batch_size, frames);
    }
}

std::vector<Prediction> InferenceEngine::predict_batch(const float* norm_xs,
                                                       const float* norm_xv,
                                                       std::size_t batch_size,
                                                       std::size_t frames) const {
    if (norm_xs == nullptr || norm_xv == nullptr) {
        throw std::invalid_argument("predict_batch: input pointers must not be null");
    }
    if (batch_size == 0 || batch_size > config_.max_batch_size) {
        throw std::invalid_argument("predict_batch: batch_size out of allowed range");
    }
    if (frames == 0 || frames > config_.max_frames) {
        throw std::invalid_argument("predict_batch: frames out of allowed range");
    }

    const std::int64_t B = static_cast<std::int64_t>(batch_size);
    const std::int64_t C = static_cast<std::int64_t>(config_.num_channels);
    const std::int64_t T = static_cast<std::int64_t>(frames);
    const std::int64_t L = static_cast<std::int64_t>(config_.vib_len);

    const std::array<std::int64_t, 3> xs_shape = {B, C, T};
    const std::array<std::int64_t, 4> xv_shape = {B, C, T, L};
    const std::size_t xs_count = static_cast<std::size_t>(B * C * T);
    const std::size_t xv_count = xs_count * static_cast<std::size_t>(L);

    // Directly bind ORT input tensors to caller-provided contiguous float buffers (no extra input copy).
    std::array<Ort::Value, 2> input_tensors = {
        Ort::Value::CreateTensor<float>(
            memory_info_, const_cast<float*>(norm_xs), xs_count, xs_shape.data(), xs_shape.size()),
        Ort::Value::CreateTensor<float>(
            memory_info_, const_cast<float*>(norm_xv), xv_count, xv_shape.data(), xv_shape.size()),
    };

    static constexpr std::array<const char*, 2> kInputNames = {"xs", "xv"};
    static constexpr std::array<const char*, 3> kOutputNames = {"lh", "lg", "joint"};

    auto output_tensors = session_.Run(Ort::RunOptions{nullptr},
                                       kInputNames.data(),
                                       input_tensors.data(),
                                       input_tensors.size(),
                                       kOutputNames.data(),
                                       kOutputNames.size());

    const float* lh_data = output_tensors[0].GetTensorData<float>();
    const float* lg_data = output_tensors[1].GetTensorData<float>();
    const float* joint_data = output_tensors[2].GetTensorData<float>();

    const std::size_t lh_dim = static_cast<std::size_t>(config_.num_hardness - 1);
    const std::size_t lg_dim = static_cast<std::size_t>(config_.num_height - 1);
    const std::size_t joint_dim =
        static_cast<std::size_t>(config_.num_hardness * config_.num_height);

    std::vector<Prediction> results;
    results.reserve(batch_size);

    for (std::size_t b = 0; b < batch_size; ++b) {
        Prediction pred;
        const float* lh_row = lh_data + b * lh_dim;
        const float* lg_row = lg_data + b * lg_dim;
        const float* joint_row = joint_data + b * joint_dim;

        pred.lh.assign(lh_row, lh_row + lh_dim);
        pred.lg.assign(lg_row, lg_row + lg_dim);
        pred.joint_logits.assign(joint_row, joint_row + joint_dim);

        compute_softmax(joint_row, joint_dim, pred.joint_probs);

        const auto best_it = std::max_element(pred.joint_logits.begin(), pred.joint_logits.end());
        pred.joint_class = static_cast<int>(std::distance(pred.joint_logits.begin(), best_it));
        pred.hardness_class = pred.joint_class / config_.num_height;
        pred.height_class = pred.joint_class % config_.num_height;
        pred.confidence = pred.joint_probs[static_cast<std::size_t>(pred.joint_class)];

        results.push_back(std::move(pred));
    }

    return results;
}

Prediction InferenceEngine::predict_one(const float* norm_xs,
                                        const float* norm_xv,
                                        std::size_t frames) const {
    auto batch = predict_batch(norm_xs, norm_xv, /*batch_size=*/1, frames);
    return std::move(batch[0]);
}

}  // namespace tactile
