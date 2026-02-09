# asr-rs Performance

Pure Rust, CPU-only ASR inference using [candle](https://github.com/huggingface/candle). No GPU, CUDA, ONNX, or Python runtime required.

Benchmarks on AMD Ryzen 7 5800H (single thread, 4.46 GHz boost).

## Models at a Glance

| | Parakeet CTC | EOU | Nemotron Streaming |
|---|---|---|---|
| Parameters | 600M | 120M | 600M |
| Disk | 2.4 GB | 459 MB | 2.3 GB |
| RAM | ~3 GB | ~550 MB | ~3 GB |
| Load time | 3.9 s | 0.7 s | 2.6 s |
| RTF | 0.13 | 0.08 | 0.50–0.86 |
| WER (42.6 s test) | 7.0% | 26.8% | — |
| Streaming | No | Yes (RNNT) | Yes (cache-aware) |

**RTF** = inference time / audio duration. Lower is better. RTF < 1.0 means faster than real-time.

## Parakeet CTC 1.1B

NVIDIA NeMo FastConformer encoder (24 layers, 1024-dim, 8-head, kernel 9) with CTC head. Greedy decode, no language model.

- 5.4 s to transcribe 42.6 s of audio (8x real-time)
- 7.0% WER — best accuracy of all three models
- No streaming capability (full-context attention)
- Best for: offline batch transcription where accuracy matters most

## EOU 120M

FastConformer encoder (17 layers, 512-dim, banded attention left=70/right=1, causal convolutions) with RNNT decoder (LSTM + joint network). Originally designed for end-of-utterance detection.

- 3.4 s to transcribe 42.6 s of audio (13x real-time)
- 26.8% WER — lower accuracy but smallest footprint
- RNNT decoder enables streaming (up to 5 symbols per encoder frame)
- Best for: low-resource deployments or real-time EOU detection

## Nemotron 600M Streaming

Cache-aware Streaming FastConformer (24 layers, 1024-dim) with RNNT decoder (2-layer LSTM). Each layer group has different attention context: `[[70,13], [70,6], [70,1], [70,0]]` — deeper layers see less future.

Each audio chunk passes through the encoder once. Per-layer K/V and convolution caches persist across chunks, so no re-encoding is needed.

**Chunk presets** control the latency/quality tradeoff:

| Preset | Latency | RTF (11 s audio) |
|---|---|---|
| 80 ms | 80 ms | > 3.0 (slower than real-time on CPU) |
| 160 ms | 160 ms | 2.5 |
| 560 ms | 560 ms | 0.86 |
| 1120 ms | 1120 ms | 0.50 |

All presets produce correct transcriptions. 560 ms is the recommended default for CPU.

- Produces punctuated output (commas, periods, capitalization)
- Best for: production streaming ASR with configurable latency

## Throughput

Single-instance sequential throughput (1 vCPU):

| Model | 10 s clip | 60 s clip | Audio-hours/hour |
|---|---|---|---|
| Parakeet CTC | 1.3 s | 7.6 s | 28 |
| EOU | 0.8 s | 4.7 s | 46 |
| Nemotron (560 ms) | 8.6 s | 51.6 s | 4 |
| Nemotron (1120 ms) | 5.0 s | 30.0 s | 7 |

Scale horizontally by running N server instances behind a load balancer. Each instance is single-threaded and serializes requests via `Mutex`.
