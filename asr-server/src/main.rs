use std::sync::Arc;

use axum::extract::{Multipart, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Json};
use axum::routing::{get, post};
use axum::Router;
use serde::Serialize;
use tokio::sync::Mutex;

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use candle_transformers::models::parakeet::ChunkPreset;
use asr_server::eou_engine::EouDecoder;
use asr_server::parakeet_engine::ParakeetDecoder;
use asr_server::streaming_engine::StreamingDecoder;

enum ModelBackend {
    Parakeet(ParakeetDecoder),
    Eou(EouDecoder),
    Streaming(StreamingDecoder),
}

struct AppState {
    backend: Mutex<ModelBackend>,
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
}

#[derive(Serialize)]
struct TranscriptionResponse {
    text: String,
    segments: Vec<SegmentResponse>,
}

#[derive(Serialize)]
struct SegmentResponse {
    start: f64,
    end: f64,
    text: String,
}

#[derive(Serialize)]
struct ErrorResponse {
    error: ErrorDetail,
}

#[derive(Serialize)]
struct ErrorDetail {
    message: String,
    r#type: &'static str,
}

fn error_response(status: StatusCode, message: String) -> impl IntoResponse {
    (
        status,
        Json(ErrorResponse {
            error: ErrorDetail {
                message,
                r#type: "invalid_request_error",
            },
        }),
    )
}

async fn health() -> Json<HealthResponse> {
    Json(HealthResponse { status: "ok" })
}

async fn transcribe(
    State(state): State<Arc<AppState>>,
    mut multipart: Multipart,
) -> Result<Json<TranscriptionResponse>, impl IntoResponse> {
    let mut wav_bytes: Option<Vec<u8>> = None;
    let mut chunk_preset_name: Option<String> = None;

    while let Ok(Some(field)) = multipart.next_field().await {
        let name = field.name().unwrap_or("").to_string();
        match name.as_str() {
            "file" => match field.bytes().await {
                Ok(bytes) => wav_bytes = Some(bytes.to_vec()),
                Err(e) => {
                    return Err(error_response(
                        StatusCode::BAD_REQUEST,
                        format!("Failed to read file field: {e}"),
                    ));
                }
            },
            "chunk_preset" => {
                if let Ok(text) = field.text().await {
                    chunk_preset_name = Some(text);
                }
            }
            _ => {}
        }
    }

    let wav_bytes = match wav_bytes {
        Some(b) => b,
        None => {
            return Err(error_response(
                StatusCode::BAD_REQUEST,
                "Missing 'file' field in multipart form".to_string(),
            ));
        }
    };

    let mut backend = state.backend.lock().await;
    match &mut *backend {
        ModelBackend::Parakeet(decoder) => match decoder.transcribe(&wav_bytes) {
            Ok(result) => Ok(Json(TranscriptionResponse {
                text: result.text,
                segments: vec![],
            })),
            Err(e) => Err(error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("Transcription failed: {e}"),
            )),
        },
        ModelBackend::Eou(decoder) => match decoder.transcribe(&wav_bytes) {
            Ok(result) => Ok(Json(TranscriptionResponse {
                text: result.text,
                segments: vec![],
            })),
            Err(e) => Err(error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("Transcription failed: {e}"),
            )),
        },
        ModelBackend::Streaming(decoder) => {
            // Apply per-request chunk preset if provided
            let prev_preset = if let Some(ref name) = chunk_preset_name {
                match ChunkPreset::from_str_name(name) {
                    Some(p) => {
                        let prev = decoder.chunk_preset();
                        decoder.set_chunk_preset(p);
                        Some(prev)
                    }
                    None => {
                        return Err(error_response(
                            StatusCode::BAD_REQUEST,
                            format!(
                                "Unknown chunk_preset '{}'. Valid: 80ms, 160ms, 560ms, 1120ms, ultralow, low, medium, high",
                                name
                            ),
                        ));
                    }
                }
            } else {
                None
            };

            let result = decoder.transcribe(&wav_bytes);

            // Restore previous preset
            if let Some(prev) = prev_preset {
                decoder.set_chunk_preset(prev);
            }

            match result {
                Ok(result) => Ok(Json(TranscriptionResponse {
                    text: result.text,
                    segments: vec![],
                })),
                Err(e) => Err(error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("Transcription failed: {e}"),
                )),
            }
        }
    }
}

fn load_parakeet_model_data() -> anyhow::Result<asr_server::parakeet_engine::ParakeetModelData> {
    let model_dir = std::env::var("MODEL_DIR").unwrap_or_else(|_| "model".to_string());
    asr_server::load_parakeet_model_data(&model_dir)
}

fn load_eou_model_data() -> anyhow::Result<asr_server::eou_engine::EouModelData> {
    let model_dir = std::env::var("MODEL_DIR").unwrap_or_else(|_| "model".to_string());
    asr_server::load_eou_model_data(&model_dir)
}

fn load_streaming_model_data() -> anyhow::Result<asr_server::streaming_engine::StreamingModelData> {
    let model_dir = std::env::var("MODEL_DIR").unwrap_or_else(|_| "model".to_string());
    asr_server::load_streaming_model_data(&model_dir)
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt::init();

    let model_type = std::env::var("MODEL_TYPE").ok();

    let Some(model_type) = model_type else {
        anyhow::bail!("MODEL_TYPE env var required. Valid: parakeet, eou, streaming");
    };

    tracing::info!("Loading model (type={model_type})...");

    let backend = match model_type.as_str() {
        "parakeet" => {
            let md = load_parakeet_model_data()?;
            tracing::info!("Parakeet model data loaded");
            let decoder = ParakeetDecoder::load(md)?;
            tracing::info!("Parakeet decoder initialized");
            ModelBackend::Parakeet(decoder)
        }
        "eou" => {
            let md = load_eou_model_data()?;
            tracing::info!("EOU model data loaded");
            let decoder = EouDecoder::load(md)?;
            tracing::info!("EOU decoder initialized");
            ModelBackend::Eou(decoder)
        }
        "streaming" => {
            let md = load_streaming_model_data()?;
            tracing::info!("Streaming model data loaded");
            let decoder = StreamingDecoder::load(md)?;
            tracing::info!(
                "Streaming decoder initialized (chunk_preset={}, latency={}ms, mel_frames={})",
                decoder.chunk_preset(),
                decoder.chunk_preset().latency_ms(),
                decoder.chunk_preset().mel_frames(),
            );
            ModelBackend::Streaming(decoder)
        }
        other => {
            anyhow::bail!(
                "Unknown MODEL_TYPE '{}'. Valid: parakeet, eou, streaming",
                other
            );
        }
    };

    let state = Arc::new(AppState {
        backend: Mutex::new(backend),
    });

    tracing::info!("READY");

    let app = Router::new()
        .route("/health", get(health))
        .route("/v1/audio/transcriptions", post(transcribe))
        .with_state(state);

    let bind_addr = std::env::var("BIND_ADDR").unwrap_or_else(|_| "0.0.0.0:8080".to_string());
    tracing::info!("Listening on {bind_addr}");

    let listener = tokio::net::TcpListener::bind(&bind_addr).await?;
    axum::serve(listener, app).await?;

    Ok(())
}
