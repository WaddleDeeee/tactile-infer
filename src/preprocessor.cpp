#include "tactile/preprocessor.h"

#include <fstream>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace tactile {

namespace {

int parse_json_int(const std::string& text, const std::string& key) {
    const std::regex pattern("\"" + key + "\"\\s*:\\s*(-?\\d+)");
    std::smatch match;
    if (!std::regex_search(text, match, pattern)) {
        throw std::runtime_error("Missing integer field '" + key + "' in stats JSON");
    }
    return std::stoi(match[1].str());
}

std::vector<float> parse_json_float_array(const std::string& text, const std::string& key) {
    const std::regex arr_pattern("\"" + key + "\"\\s*:\\s*\\[([^\\]]*)\\]");
    std::smatch match;
    if (!std::regex_search(text, match, arr_pattern)) {
        throw std::runtime_error("Missing float array field '" + key + "' in stats JSON");
    }

    std::vector<float> values;
    std::stringstream ss(match[1].str());
    std::string token;
    while (std::getline(ss, token, ',')) {
        // Trim whitespace around each number
        const std::size_t first = token.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) {
            continue;
        }
        const std::size_t last = token.find_last_not_of(" \t\r\n");
        values.push_back(std::stof(token.substr(first, last - first + 1)));
    }
    return values;
}

void validate_stats(const ChannelStats& st) {
    if (st.num_channels <= 0) {
        throw std::invalid_argument("ChannelStats: num_channels must be positive");
    }
    const std::size_t c = static_cast<std::size_t>(st.num_channels);
    if (st.s_mu.size() != c || st.s_sd.size() != c ||
        st.v_mu.size() != c || st.v_sd.size() != c) {
        throw std::invalid_argument("ChannelStats: array sizes must match num_channels");
    }
    for (std::size_t i = 0; i < c; ++i) {
        if (st.s_sd[i] <= 0.0f || st.v_sd[i] <= 0.0f) {
            throw std::invalid_argument("ChannelStats: standard deviations must be positive");
        }
    }
}

}  // namespace

ChannelStats load_stats_json(const std::string& json_path) {
    std::ifstream ifs(json_path);
    if (!ifs.is_open()) {
        throw std::runtime_error("Failed to open stats JSON file: " + json_path);
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string content = oss.str();

    ChannelStats st;
    st.num_channels = parse_json_int(content, "C");
    st.default_frames = parse_json_int(content, "T");
    st.vib_len = parse_json_int(content, "L");
    st.num_hardness = parse_json_int(content, "Kh");
    st.num_height = parse_json_int(content, "Kg");
    st.s_mu = parse_json_float_array(content, "s_mu");
    st.s_sd = parse_json_float_array(content, "s_sd");
    st.v_mu = parse_json_float_array(content, "v_mu");
    st.v_sd = parse_json_float_array(content, "v_sd");

    validate_stats(st);
    return st;
}

SignalPreprocessor::SignalPreprocessor(ChannelStats stats) : stats_(std::move(stats)) {
    validate_stats(stats_);
}

void SignalPreprocessor::normalize_stress(const float* raw_xs,
                                          float* out_xs,
                                          std::size_t batch_size,
                                          std::size_t frames) const {
    if (raw_xs == nullptr || out_xs == nullptr) {
        throw std::invalid_argument("normalize_stress: input/output pointers must not be null");
    }
    if (batch_size == 0 || frames == 0) {
        throw std::invalid_argument("normalize_stress: batch_size and frames must be > 0");
    }

    const std::size_t C = static_cast<std::size_t>(stats_.num_channels);
    for (std::size_t b = 0; b < batch_size; ++b) {
        for (std::size_t c = 0; c < C; ++c) {
            const float mu = stats_.s_mu[c];
            const float sd = stats_.s_sd[c];
            const std::size_t base = (b * C + c) * frames;
            // Inner loop runs over contiguous memory for cache friendliness & SIMD auto-vectorization.
            for (std::size_t t = 0; t < frames; ++t) {
                out_xs[base + t] = (raw_xs[base + t] - mu) / sd;
            }
        }
    }
}

void SignalPreprocessor::normalize_vib(const float* raw_xv,
                                       float* out_xv,
                                       std::size_t batch_size,
                                       std::size_t frames,
                                       std::size_t vib_len) const {
    if (raw_xv == nullptr || out_xv == nullptr) {
        throw std::invalid_argument("normalize_vib: input/output pointers must not be null");
    }
    if (batch_size == 0 || frames == 0 || vib_len == 0) {
        throw std::invalid_argument("normalize_vib: dimensions must be > 0");
    }

    const std::size_t C = static_cast<std::size_t>(stats_.num_channels);
    const std::size_t stride_per_channel = frames * vib_len;
    for (std::size_t b = 0; b < batch_size; ++b) {
        for (std::size_t c = 0; c < C; ++c) {
            const float mu = stats_.v_mu[c];
            const float sd = stats_.v_sd[c];
            const std::size_t base = (b * C + c) * stride_per_channel;
            // All T * L samples of channel (b, c) share the same (mu, sd) and sit contiguously in RAM.
            for (std::size_t i = 0; i < stride_per_channel; ++i) {
                out_xv[base + i] = (raw_xv[base + i] - mu) / sd;
            }
        }
    }
}

}  // namespace tactile
