#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>

namespace tactile {

struct EngineConfig {
    std::string model_path;
    int intra_op_threads = 1;  // Keep 1 by default to avoid thread oversubscription under batch workers
    int inter_op_threads = 1;
    int num_channels = 3;      // C
    int vib_len = 150;         // L
    int num_hardness = 4;      // Kh (levels: 30 / 50 / 70 / 90)
    int num_height = 5;        // Kg (levels: 0..4)
    std::size_t max_batch_size = 64;
    std::size_t max_frames = 256;
};

struct Prediction {
    int joint_class = 0;     // 0 .. Kh*Kg - 1
    int hardness_class = 0;  // 0 .. Kh - 1
    int height_class = 0;    // 0 .. Kg - 1
    float confidence = 0.0f; // Top-1 softmax probability in [0, 1]

    std::vector<float> lh;            // CORAL hardness logits, size Kh - 1
    std::vector<float> lg;            // CORAL height logits,   size Kg - 1
    std::vector<float> joint_logits;  // Joint class scores,    size Kh * Kg
    std::vector<float> joint_probs;   // Softmax probabilities, size Kh * Kg
};

// RAII wrapper around ONNX Runtime Ort::Session (non-copyable).
// Expects already-normalized inputs:
//   norm_xs: contiguous float32 [B, C, T]
//   norm_xv: contiguous float32 [B, C, T, L]
class InferenceEngine {
public:
    explicit InferenceEngine(const EngineConfig& config);

    // Non-copyable: owns heavy ONNX Runtime session resources.
    InferenceEngine(const InferenceEngine&) = delete;
    InferenceEngine& operator=(const InferenceEngine&) = delete;

    // Runs dummy inferences to warm up internal ORT memory arenas and thread pools.
    void warmup(std::size_t batch_size = 1, std::size_t frames = 50, int iterations = 3) const;

    // Runs a batch of B normalized samples and returns B decoded predictions.
    std::vector<Prediction> predict_batch(const float* norm_xs,
                                          const float* norm_xv,
                                          std::size_t batch_size,
                                          std::size_t frames) const;

    // Convenience helper for single-sample inference (B = 1).
    Prediction predict_one(const float* norm_xs,
                           const float* norm_xv,
                           std::size_t frames) const;

    const EngineConfig& config() const noexcept { return config_; }

private:
    EngineConfig config_;
    Ort::Env env_;
    Ort::SessionOptions session_options_;
    mutable Ort::Session session_{nullptr};
    Ort::MemoryInfo memory_info_;
};

}  // namespace tactile
