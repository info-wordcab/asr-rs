# asr-rs

Pure-Rust automatic speech recognition. No Python, no ONNX, no CUDA — just a single static binary that loads NeMo model weights and serves an HTTP transcription API.

Built on [candle](https://github.com/huggingface/candle) for tensor ops and [axum](https://github.com/tokio-rs/axum) for HTTP. Ships as a **10 MB** Docker image (`FROM scratch`).

## Models

Three NVIDIA NeMo model backends, all running CPU-only inference in pure Rust:

| Model | Parameters | RTF | WER | Streaming |
|---|---|---|---|---|
| **Parakeet CTC 1.1B** | 600M | 0.13 (8x RT) | 7.0% | No |
| **EOU 120M** | 120M | 0.08 (13x RT) | 26.8% | Yes |
| **Nemotron 600M** | 600M | 0.50–0.86 | Low | Yes (cache-aware) |

RTF = inference time / audio duration. All benchmarks single-threaded on AMD Ryzen 7 5800H.

- **Parakeet CTC** — FastConformer encoder + CTC head. Best accuracy, no streaming.
- **EOU** — Smaller FastConformer + RNNT decoder. Fastest inference, streaming-capable.
- **Nemotron Streaming** — Cache-aware FastConformer + RNNT with configurable latency presets (80ms–1120ms). Produces punctuated output. Each chunk encoded once with persistent KV/conv caches.

## Quick Start

### Docker

```bash
docker build -t asr-rs .

docker run --rm -p 8080:8080 \
  -e MODEL_TYPE=streaming \
  -v /path/to/nemotron-model:/model:ro \
  asr-rs
```

### Native

```bash
cd asr-server

MODEL_TYPE=streaming MODEL_DIR=/path/to/nemotron-model \
  cargo run --release --bin asr-server
```

### Transcribe

```bash
curl -X POST localhost:8080/v1/audio/transcriptions -F file=@audio.wav
```

## API

```
POST /v1/audio/transcriptions    multipart/form-data
GET  /health
```

| Field | Required | Description |
|---|---|---|
| `file` | Yes | WAV audio (16 kHz mono) |
| `chunk_preset` | No | Override streaming latency: `80ms`, `160ms`, `560ms`, `1120ms` |

## Environment Variables

| Variable | Values | Default |
|---|---|---|
| `MODEL_TYPE` | `parakeet`, `eou`, `streaming` | required |
| `MODEL_DIR` | Path to model weights | `model` |
| `BIND_ADDR` | Listen address | `0.0.0.0:8080` |
| `CHUNK_PRESET` | Streaming chunk preset | `medium` (560ms) |

## Weight Conversion

Model weights must be converted from NeMo `.nemo` format to safetensors:

```bash
# EOU model
python convert_eou.py /path/to/eou.nemo eou-model/

# Nemotron streaming model
python convert_nemotron.py /path/to/nemotron.nemo nemotron-model/
```

Each output directory will contain `model.safetensors`, `tokenizer.json`, and `config.json`.

## Architecture

```
asr-rs/
├── candle/                  Stripped candle fork (core + nn + transformers)
│   └── candle-transformers/
│       └── models/parakeet/ FastConformer, CTC, RNNT, streaming encoder
├── asr-server/              HTTP server + model loading
│   └── src/
│       ├── main.rs          Axum server, model dispatch
│       ├── parakeet_engine  CTC greedy decoder
│       ├── eou_engine       RNNT greedy decoder
│       └── streaming_engine Cache-aware streaming RNNT decoder
├── convert_eou.py           NeMo → safetensors (EOU)
└── convert_nemotron.py      NeMo → safetensors (Nemotron)
```

The server is single-threaded (`tokio current_thread` + `Mutex<ModelBackend>`). Scale horizontally by running multiple instances behind a load balancer.

## License

candle fork: MIT / Apache-2.0 (see `candle/candle-core/LICENSE`)
