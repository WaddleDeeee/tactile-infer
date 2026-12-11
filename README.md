# tactile-infer

High-throughput, low-latency **C++17 / ONNX Runtime** inference engine for dual-modal **FBG (Fiber Bragg Grating) tactile sensing** signals (static stress + high-frequency vibration).

Designed as a standalone, dependency-light inference service component featuring zero-copy ONNX Runtime tensor binding, cache-friendly per-channel preprocessing, and a custom multi-threaded **Dynamic Batching** scheduler with bounded-queue backpressure, reusable per-worker buffers, and graceful shutdown.

> **Scope & Confidentiality Note**: The unpublished research training codebase, real 1.6 GB sensor dataset, and trained research weights are intentionally excluded from this public repository (`.gitignore`d under `local_assets/`). A sanitized, contract-compatible synthetic stub model (`assets/demo_tactile.onnx`, 12.9 KB) and synthetic waveforms (`assets/demo_golden/`) are included so anyone—and CI—can build and verify the complete C++ pipeline out of the box. All benchmarks reported below were measured via **offline sensor stream replay in memory** rather than live hardware acquisition.

---

## Architecture

```text
  Concurrent Producers (e.g., multi-arm FBG streams)
        │  submit(raw_xs [C*T], raw_xv [C*T*L]) -> std::future<InferResult>
        ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │                    BatchInferenceServer (C++17)                     │
  │  • Bounded std::deque (max_queue_size backpressure -> kQueueFull)   │
  │  • std::mutex + std::condition_variable (head-anchored wait_until)  │
  │  • Dispatches on max_batch_size OR max_wait_us deadline             │
  │  • Graceful shutdown(): drains accepted requests before joining     │
  └───────────────────┬───────────────────────────────┬─────────────────┘
                      │ Worker 0 (intra_threads=1)    │ Worker K-1 (intra_threads=1)
                      ▼                               ▼
           Pre-allocated Batch Buffers       Pre-allocated Batch Buffers
           (zero hot-path heap allocs)       (zero hot-path heap allocs)
                      │                               │
                      ▼                               ▼
             SignalPreprocessor               SignalPreprocessor
        (contiguous per-channel z-score) (contiguous per-channel z-score)
                      │                               │
                      └──────────────┬────────────────┘
                                     ▼
               InferenceEngine (RAII Ort::Session, Zero-Copy View)
         Inputs: xs [B, 3, T], xv [B, 3, T, 150]  (dynamic B & dynamic T)
         Outputs: lh [B, 3], lg [B, 4], joint [B, 20] -> decoded Prediction
                                     │
                                     ▼
                std::promise::set_value -> caller std::future::get()
```

### Key Engineering Features
- **Strict Numerical Parity**: C++ `SignalPreprocessor` matches Python reference normalization to `< 1e-6`; end-to-end C++ `InferenceEngine` matches PyTorch reference outputs (`lh`, `lg` max abs diff `< 1e-5`, joint probability max abs diff `< 1e-6`, `100%` class match across `B=1`, `B=16`, and dynamic prefix lengths `T=10/25/50`).
- **RAII & Safe Resource Ownership**: `InferenceEngine` and `BatchInferenceServer` are non-copyable and deterministically release ONNX Runtime sessions and join worker threads on destruction.
- **Dynamic Batching with Backpressure**: Producers receive `std::future<InferResult>` immediately without blocking on model execution; overflow fails fast with `SubmitStatus::kQueueFull` to prevent unbounded memory growth.
- **Thread Oversubscription Control**: Explicit `SetIntraOpNumThreads(1)` per session prevents internal ORT thread pools from contending with external worker threads under multi-client load.
- **Sanitizer-Verified**: Passes full GoogleTest suite under **AddressSanitizer + UndefinedBehaviorSanitizer + LeakSanitizer** with zero leaks and zero compiler warnings (`-Wall -Wextra -Wpedantic`).

---

## Benchmarks (Offline FBG Stream Replay)

**Test Environment**:
- **C++ Engine**: Ubuntu 24.04 VM (4 vCPU, Intel Core Ultra 5 338H, 11 GB RAM), `g++ 13.3.0` (`-O3` Release), ONNX Runtime `v1.32.0` CPU SDK.
- **Python Baseline**: PyTorch `2.15.0+cpu` on the same physical CPU (same end-to-end scope: raw `float32` signal → per-channel z-score normalization → forward pass → `argmax` decode).
- Every sample in every run is verified against its exact reference class (`Err = 0` across all runs).

### 1. Cross-Framework & Dynamic Batching Comparison (`FOH-GRU`, `T = 50`)

| Configuration | Throughput (samples/s) | Speedup vs PyTorch (1T) | Avg (ms) | P50 (ms) | P99 (ms) | Avg Batch | Peak RSS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Python PyTorch (1 thread, `B=1`) | 280.6 | 1.00× | 3.56 | 3.31 | — | 1.00 | — |
| Python PyTorch (4 threads, `B=1`) | 305.9 | 1.09× | 3.27 | 2.92 | — | 1.00 | — |
| C++ ORT Single (`1T, B=1`) | 543.1 | **1.94×** | 1.84 | **1.70** | 3.13 | 1.00 | — |
| C++ ORT Single (`intra=4, B=1`) | 719.5 | 2.56× | 1.39 | **1.20** | 2.76 | 1.00 | 182 MB |
| C++ DynBatch (`W=2, B=4, ORT=1T`, 16 clients) | 973.9 | 3.47× | 16.16 | 16.28 | 18.51 | 4.00 | 180 MB |
| **C++ DynBatch (`W=4, B=4, ORT=1T`, 32 clients)** | **1,737.8** | **6.19×** *(5.68× vs PT-4T)* | 17.04 | 17.14 | **19.87** | 3.96 | **180 MB** |
| C++ DynBatch (`W=4, B=8, ORT=1T`, 32 clients) | 1,675.9 | 5.97× | 18.63 | 18.54 | 24.15 | 7.84 | 180 MB |
| C++ DynBatch (`W=4, B=16, ORT=1T`, 32 clients) | 1,058.9 | 3.77× | 29.35 | 34.17 | 39.94 | 9.76 | 180 MB |
| C++ DynBatch (`W=4, B=4, ORT=4T` — *oversubscribed*) | 978.6 | 3.49× | 30.80 | 31.59 | 47.03 | 4.00 | 182 MB |

**Key Performance Findings**:
1. **Avoiding Thread Oversubscription (`+77.6%` throughput, `-58%` P99)**: Leaving ORT at `intra_op_threads=4` alongside 4 external workers causes 16 threads to thrash 4 cores (`978.6 s/s`, `P99 47.0 ms`). Pinning `intra_op_threads=1` yields `1,737.8 s/s` with `P99 19.9 ms`.
2. **Cache-Aware Batch Sweet Spot (`B=4` vs `B=16`)**: Because each sample's vibration tensor `[3, 50, 150]` already flattens into `150` 1D-Conv slices internally (~90 KB raw), scaling outer batch size to `B=16` (~1.44 MB raw + multi-MB intermediate activations per worker) spills L2/L3 cache and degrades throughput from `1,737.8 s/s` to `1,058.9 s/s`.

### 2. Multi-Backbone Comparison in C++ ORT (`T = 50`, same I/O contract)

| Backbone | ONNX Size | Graph Nodes | C++ Single P50 | C++ Peak (`W=4, B=4`) | Peak RSS |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`FOH-GRU` (Primary)** | 463 KB | 148 | **1.70 ms** | **1,737.8 samples/s** | 180 MB |
| `FOH-TCN` | 362 KB | 123 | **1.67 ms** | **1,775.6 samples/s** | 181 MB |
| `FOH-Mamba` (unrolled `T=50`) | 2,663 KB | 1,286 | 215.08 ms | 15.9 samples/s | 1,116 MB |

> Pure-Python recurrent scan (`mambapy`) unrolls into 1,286 fragmented ONNX operators at `T=50`, incurring severe CPU scheduling and memory overhead (>100× slower than `FOH-GRU` and `FOH-TCN`).

### 3. Dynamic Prefix-Length Scaling (`FOH-GRU`, single `.onnx` file)

| Prefix Length `T` | C++ Single P50 | C++ Peak Throughput (`W=4`) | 32-Client P99 | Peak RSS |
| :---: | :---: | :---: | :---: | :---: |
| **`T = 10`** | **0.37 ms** | **8,783.9 samples/s** (`B=8`) | 6.54 ms | 63.7 MB |
| **`T = 25`** | **0.87 ms** | **3,680.0 samples/s** (`B=4`) | 13.27 ms | 105.0 MB |
| **`T = 50`** | **1.70 ms** | **1,737.8 samples/s** (`B=4`) | 19.87 ms | 180.3 MB |

---

## Project Structure

```text
tactile-infer/
├── CMakeLists.txt                  # Portable CMake build (ORT auto-discovery, GTest, Sanitizers)
├── .github/workflows/ci.yml        # GitHub Actions CI (Release + ASan/UBSan/LSan)
├── include/tactile/
│   ├── preprocessor.h              # ChannelStats loader & cache-friendly SignalPreprocessor
│   ├── inference_engine.h          # RAII InferenceEngine (ONNX Runtime zero-copy wrapper)
│   └── batch_server.h              # Multi-threaded Dynamic Batching server
├── src/
│   ├── preprocessor.cpp
│   ├── inference_engine.cpp
│   ├── batch_server.cpp
│   ├── main.cpp                    # End-to-end single-sample inference demo
│   └── bench_main.cpp              # Closed-loop offline sensor stream replay benchmark
├── tests/
│   ├── test_preprocessor.cpp       # Formula, in-place, validation, & Python golden parity tests
│   ├── test_inference_engine.cpp   # Guard checks, dynamic prefix, & PyTorch golden parity tests
│   └── test_batch_server.cpp       # Timeout flush, 8-thread concurrency, backpressure, shutdown
└── assets/                         # Sanitized public stub model & 4 synthetic golden samples
```

---

## Quick Start (Linux x64)

### Prerequisites
- `g++` (C++17) and `cmake >= 3.18`
- `libgtest-dev` (`sudo apt install libgtest-dev`)
- [ONNX Runtime Linux x64 CPU SDK](https://github.com/microsoft/onnxruntime/releases) (e.g., extracted to `~/deps/onnxruntime` or passed via `-DONNXRUNTIME_ROOT=...`)

### Build & Run Tests (Release)
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_ROOT=$HOME/deps/onnxruntime
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure
```

### Run Demo & Offline Replay Benchmark
```bash
# Uses local_assets/foh_gru.onnx if present; otherwise falls back to assets/demo_tactile.onnx
./build/tactile_infer_demo
./build/tactile_bench --samples 400 --frames 50
```

### Run Memory & Concurrency Sanitizers (ASan + UBSan + LSan)
```bash
cmake -S . -B build_asan -DCMAKE_BUILD_TYPE=Debug -DTACTILE_ENABLE_SANITIZERS=ON \
      -DONNXRUNTIME_ROOT=$HOME/deps/onnxruntime
cmake --build build_asan -j"$(nproc)"
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
  ctest --test-dir build_asan --output-on-failure -V
```

### Plug In Your Own ONNX Model
Any dual-modal model exposing inputs `xs: float32[B, C, T]`, `xv: float32[B, C, T, L]` and outputs `lh: float32[B, Kh-1]`, `lg: float32[B, Kg-1]`, `joint: float32[B, Kh*Kg]` works directly:
```bash
./build/tactile_bench \
  --model path/to/model.onnx \
  --stats path/to/stats.json \
  --golden_dir path/to/golden_dir \
  --frames 50 --samples 400
```
