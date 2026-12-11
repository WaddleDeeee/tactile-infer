#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace tactile {

// Per-channel normalization statistics exported from training split_stats.npz.
struct ChannelStats {
    int num_channels = 0;    // C (default 3)
    int default_frames = 0;  // T (default 50)
    int vib_len = 0;         // L (default 150)
    int num_hardness = 0;    // Kh (default 4)
    int num_height = 0;      // Kg (default 5)

    std::vector<float> s_mu;  // Static stress mean, size C
    std::vector<float> s_sd;  // Static stress std,  size C
    std::vector<float> v_mu;  // Vibration mean,     size C
    std::vector<float> v_sd;  // Vibration std,      size C
};

// Loads channel statistics from a lightweight stats JSON file (zero external deps).
ChannelStats load_stats_json(const std::string& json_path);

// Applies per-channel z-score normalization: out = (raw - mu) / sd.
// Supports both separate buffers and in-place normalization (raw == out)
// so hot inference paths can reuse pre-allocated buffers without heap churn.
class SignalPreprocessor {
public:
    explicit SignalPreprocessor(ChannelStats stats);

    // Normalizes static stress tensor with contiguous layout [B, C, T].
    void normalize_stress(const float* raw_xs,
                          float* out_xs,
                          std::size_t batch_size,
                          std::size_t frames) const;

    // Normalizes high-frequency vibration tensor with contiguous layout [B, C, T, L].
    void normalize_vib(const float* raw_xv,
                       float* out_xv,
                       std::size_t batch_size,
                       std::size_t frames,
                       std::size_t vib_len) const;

    const ChannelStats& stats() const noexcept { return stats_; }

private:
    ChannelStats stats_;
};

}  // namespace tactile
