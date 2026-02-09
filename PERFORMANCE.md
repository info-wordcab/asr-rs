# asr-rs Performance

Pure Rust, CPU-only ASR inference using [candle](https://github.com/huggingface/candle). No GPU, CUDA, ONNX, or Python runtime required.

Benchmarks on AMD Ryzen 7 5800H (single thread, 4.46 GHz boost). Binary built with `lto = "thin"`, `codegen-units = 1`.

## Models at a Glance

| | Parakeet CTC | EOU | Nemotron Streaming |
|---|---|---|---|
| Parameters | 600M | 120M | 600M |
| Disk | 2.4 GB | 459 MB | 2.3 GB |
| RAM | ~3 GB | ~550 MB | ~3 GB |
| Load time | 3.8 s | 0.8 s | 2.6 s |
| RTF (11 s) | 0.21 | 0.09 | 0.72–1.19 |
| RTF (55 s) | 0.22 | 0.11 | — |
| Streaming | No | Yes (RNNT) | Yes (cache-aware) |

**RTF** = inference time / audio duration. Lower is better. RTF < 1.0 means faster than real-time.

## Parakeet CTC 1.1B

NVIDIA NeMo FastConformer encoder (24 layers, 1024-dim, 8-head, kernel 9) with CTC head. Greedy decode, no language model.

- 2.3 s to transcribe 11 s of audio (RTF 0.21)
- 12.1 s to transcribe 55 s of audio (RTF 0.22)
- Best accuracy of all three models
- No streaming capability (full-context attention)
- Best for: offline batch transcription where accuracy matters most

## EOU 120M

FastConformer encoder (17 layers, 512-dim, banded attention left=70/right=1, causal convolutions) with RNNT decoder (LSTM + joint network). Originally designed for end-of-utterance detection.

- 0.96 s to transcribe 11 s of audio (RTF 0.088)
- 5.9 s to transcribe 55 s of audio (RTF 0.107)
- Smallest footprint (459 MB on disk)
- RNNT decoder enables streaming (up to 5 symbols per encoder frame)
- Best for: low-resource deployments or real-time EOU detection

## Nemotron 600M Streaming

Cache-aware Streaming FastConformer (24 layers, 1024-dim) with RNNT decoder (2-layer LSTM). Each layer group has different attention context: `[[70,13], [70,6], [70,1], [70,0]]` — deeper layers see less future.

Each audio chunk passes through the encoder once. Per-layer K/V and convolution caches persist across chunks, so no re-encoding is needed.

**Chunk presets** (measured on 11 s JFK audio):

| Preset | Latency | Inference | RTF | Mel Chunks |
|---|---|---|---|---|
| 160 ms | 160 ms | 34.5 s | 3.14 | 69 |
| 560 ms | 560 ms | 13.0 s | 1.19 | 20 |
| 1120 ms | 1120 ms | 7.9 s | 0.72 | 10 |

All presets produce correct, punctuated transcriptions. 1120 ms is the recommended preset for CPU (only one that runs faster than real-time).

- Produces punctuated output (commas, periods, capitalization)
- Best for: production streaming ASR with configurable latency

## Throughput

Single-instance sequential throughput estimates (1 vCPU), extrapolated from measured RTF:

| Model | 10 s clip | 60 s clip | Audio-hours/hour |
|---|---|---|---|
| Parakeet CTC | 2.1 s | 13.2 s | 16 |
| EOU | 0.9 s | 5.9 s | 34 |
| Nemotron (1120 ms) | 7.2 s | 43.2 s | 5 |
| Nemotron (560 ms) | 11.9 s | 71.4 s | 3 |

Scale horizontally by running N server instances behind a load balancer. Each instance is single-threaded and serializes requests via `Mutex`.

## Docker Image

10 MB (`FROM scratch` + static musl binary). Model weights are volume-mounted at runtime.
