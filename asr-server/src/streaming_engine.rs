//! Streaming decoder engine for Nemotron-style cache-aware FastConformer + RNNT.
//!
//! Unlike the EOU engine which re-encodes the entire audio buffer on every call,
//! this engine processes each audio chunk exactly once using activation caches.

use anyhow::Error as E;
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::parakeet::{self, audio, streaming::*, ChunkPreset, Config};
use tokenizers::Tokenizer;

pub struct StreamingModelData {
    pub weights: Vec<u8>,
    pub tokenizer: Vec<u8>,
    pub config: Vec<u8>,
}

pub struct TranscriptionResult {
    pub text: String,
}

pub struct StreamingDecoder {
    model: StreamingModel,
    tokenizer: Tokenizer,
    config: Config,
    blank_id: u32,
    chunk_preset: ChunkPreset,
    // Persistent state for streaming
    encoder_cache: EncoderCache,
    decoder_h: Tensor,
    decoder_c: Tensor,
    last_token: u32,
    tokens: Vec<u32>,
    /// Full accumulated PCM buffer for re-extraction.
    pcm_buffer: Vec<f32>,
    /// Number of mel frames already sent to the encoder.
    mel_frames_sent: usize,
}

impl StreamingDecoder {
    pub fn load(md: StreamingModelData) -> anyhow::Result<Self> {
        let device = Device::Cpu;
        let tokenizer = Tokenizer::from_bytes(&md.tokenizer).map_err(E::msg)?;
        let config: Config = serde_json::from_slice(&md.config)?;
        let vb = VarBuilder::from_buffered_safetensors(md.weights, parakeet::DTYPE, &device)?;
        let mut model = StreamingModel::load(vb, &config)?;

        let blank_id = config.pad_token_id;
        let dec_hidden = model.decoder_hidden_size();
        let num_layers = config.encoder_config.num_hidden_layers;
        let rnn_layers = config.decoder_rnn_layers;

        // Parse chunk preset: CHUNK_PRESET env var, fall back to MEL_CHUNK_SIZE, default Medium.
        let chunk_preset = if let Ok(name) = std::env::var("CHUNK_PRESET") {
            ChunkPreset::from_str_name(&name).unwrap_or_else(|| {
                tracing::warn!("Unknown CHUNK_PRESET '{name}', falling back to medium");
                ChunkPreset::Medium
            })
        } else if let Ok(mel_str) = std::env::var("MEL_CHUNK_SIZE") {
            if let Ok(mel) = mel_str.parse::<usize>() {
                // Map raw mel frame count to closest preset
                match mel {
                    0..=12 => ChunkPreset::UltraLow,
                    13..=36 => ChunkPreset::Low,
                    37..=84 => ChunkPreset::Medium,
                    _ => ChunkPreset::High,
                }
            } else {
                ChunkPreset::Medium
            }
        } else {
            ChunkPreset::Medium
        };

        model.set_chunk_preset(chunk_preset);

        let decoder_h = if rnn_layers > 1 {
            Tensor::zeros((rnn_layers, 1, dec_hidden), DType::F32, &device)?
        } else {
            Tensor::zeros((1, dec_hidden), DType::F32, &device)?
        };
        let decoder_c = if rnn_layers > 1 {
            Tensor::zeros((rnn_layers, 1, dec_hidden), DType::F32, &device)?
        } else {
            Tensor::zeros((1, dec_hidden), DType::F32, &device)?
        };

        tracing::info!(
            "Streaming model: vocab={}, blank={}, enc_hidden={}, dec_hidden={}, layers={}, streaming={}, chunk_preset={}",
            config.vocab_size,
            blank_id,
            config.encoder_config.hidden_size,
            dec_hidden,
            num_layers,
            config.streaming,
            chunk_preset,
        );

        Ok(Self {
            model,
            tokenizer,
            config,
            blank_id,
            chunk_preset,
            encoder_cache: EncoderCache::new(num_layers),
            decoder_h,
            decoder_c,
            last_token: blank_id,
            tokens: Vec::new(),
            pcm_buffer: Vec::new(),
            mel_frames_sent: 0,
        })
    }

    /// Process a chunk of PCM audio (16kHz, mono, f32).
    /// Returns new tokens emitted from this chunk.
    ///
    /// Accumulates PCM in a growing buffer, re-extracts mel features from the
    /// full buffer, and sends only NEW mel frames to the streaming encoder.
    /// This ensures mel features are identical to full-audio extraction.
    pub fn process_chunk(&mut self, pcm: &[f32]) -> anyhow::Result<Vec<u32>> {
        let device = Device::Cpu;
        let n_mels = self.config.encoder_config.num_mel_bins;

        // Accumulate PCM in growing buffer
        self.pcm_buffer.extend_from_slice(pcm);

        // Need enough samples for at least one STFT frame
        if self.pcm_buffer.len() < parakeet::WIN_LENGTH {
            return Ok(vec![]);
        }

        // Re-extract mel features from full buffer
        let features = audio::extract_features_eou(
            &self.pcm_buffer,
            parakeet::N_FFT,
            parakeet::HOP_LENGTH,
            parakeet::WIN_LENGTH,
            n_mels,
            parakeet::SAMPLE_RATE,
            0.97,
            parakeet::EOU_FMAX,
        );

        let total_frames = features.len() / n_mels;
        let new_frames = total_frames.saturating_sub(self.mel_frames_sent);

        if new_frames == 0 {
            return Ok(vec![]);
        }

        // Extract only the new mel frames (skip already-sent ones)
        let start = self.mel_frames_sent * n_mels;
        let new_features = &features[start..start + new_frames * n_mels];
        self.mel_frames_sent = total_frames;

        let mel_chunk = Tensor::from_slice(new_features, (1, new_frames, n_mels), &device)?;

        // Encode chunk through streaming encoder
        let encoder_out = self.model.encode_chunk(&mel_chunk, &mut self.encoder_cache)?;

        // Decode new encoder frames
        self.decode_encoder_output(&encoder_out)
    }

    /// Feed mel features directly to the streaming encoder + RNNT decoder.
    /// Returns new tokens emitted.
    pub fn process_mel_chunk(&mut self, mel_chunk: &Tensor) -> anyhow::Result<Vec<u32>> {
        let encoder_out = self.model.encode_chunk(mel_chunk, &mut self.encoder_cache)?;
        self.decode_encoder_output(&encoder_out)
    }

    /// RNNT greedy decode on encoder output frames.
    fn decode_encoder_output(&mut self, encoder_out: &Tensor) -> anyhow::Result<Vec<u32>> {
        let enc_frames = encoder_out.dim(1)?;
        if enc_frames == 0 {
            return Ok(vec![]);
        }

        let mut new_tokens = Vec::new();

        for t in 0..enc_frames {
            let frame = encoder_out.narrow(1, t, 1)?.squeeze(1)?;
            let mut syms_added = 0;

            while syms_added < 5 {
                let (logits, h_new, c_new) = self.model.decode_step(
                    &frame,
                    self.last_token,
                    &self.decoder_h,
                    &self.decoder_c,
                )?;

                let max_idx: u32 = logits.argmax(0)?.to_scalar()?;

                if max_idx == self.blank_id || max_idx as usize >= self.config.vocab_size {
                    break;
                }

                self.decoder_h = h_new;
                self.decoder_c = c_new;
                self.last_token = max_idx;
                self.tokens.push(max_idx);
                new_tokens.push(max_idx);
                syms_added += 1;
            }
        }

        Ok(new_tokens)
    }

    /// Get the full transcription text so far.
    pub fn get_text(&self) -> anyhow::Result<String> {
        let text = self
            .tokenizer
            .decode(&self.tokens, true)
            .map_err(E::msg)?;
        Ok(text)
    }

    /// Reset all state for a new utterance.
    pub fn reset(&mut self) -> anyhow::Result<()> {
        let device = Device::Cpu;
        let dec_hidden = self.model.decoder_hidden_size();
        let rnn_layers = self.config.decoder_rnn_layers;

        self.encoder_cache.reset();
        self.decoder_h = if rnn_layers > 1 {
            Tensor::zeros((rnn_layers, 1, dec_hidden), DType::F32, &device)?
        } else {
            Tensor::zeros((1, dec_hidden), DType::F32, &device)?
        };
        self.decoder_c = if rnn_layers > 1 {
            Tensor::zeros((rnn_layers, 1, dec_hidden), DType::F32, &device)?
        } else {
            Tensor::zeros((1, dec_hidden), DType::F32, &device)?
        };
        self.last_token = self.blank_id;
        self.tokens.clear();
        self.pcm_buffer.clear();
        self.mel_frames_sent = 0;
        Ok(())
    }

    /// Transcribe an entire WAV file using the streaming encoder path.
    ///
    /// Extracts mel features from the full audio once, then chunks the mel
    /// features and feeds them through the streaming encoder with caches.
    /// This validates the streaming encoder with correct mel features.
    pub fn transcribe(&mut self, wav_input: &[u8]) -> anyhow::Result<TranscriptionResult> {
        let device = Device::Cpu;
        let total_start = std::time::Instant::now();
        self.reset()?;

        let mut wav_input = std::io::Cursor::new(wav_input);
        let wav_reader = hound::WavReader::new(&mut wav_input)?;
        let spec = wav_reader.spec();
        tracing::info!("WAV spec: {spec:?}");

        if spec.sample_rate != parakeet::SAMPLE_RATE as u32 {
            anyhow::bail!(
                "wav file must have a {} Hz sampling rate, got {} Hz",
                parakeet::SAMPLE_RATE,
                spec.sample_rate
            );
        }

        let pcm_data: Vec<f32> = match spec.sample_format {
            hound::SampleFormat::Float => wav_reader
                .into_samples::<f32>()
                .collect::<Result<Vec<_>, _>>()?,
            hound::SampleFormat::Int => wav_reader
                .into_samples::<i16>()
                .map(|s| s.map(|s| s as f32 / 32768.0))
                .collect::<Result<Vec<_>, _>>()?,
        };

        let pcm_data = if spec.channels > 1 {
            pcm_data
                .chunks(spec.channels as usize)
                .map(|chunk| chunk[0])
                .collect()
        } else {
            pcm_data
        };

        let audio_duration_s = pcm_data.len() as f64 / parakeet::SAMPLE_RATE as f64;
        tracing::info!("PCM samples: {} ({:.2}s)", pcm_data.len(), audio_duration_s);

        // Extract mel features from full audio at once (same as offline)
        let n_mels = self.config.encoder_config.num_mel_bins;
        let features = audio::extract_features_eou(
            &pcm_data,
            parakeet::N_FFT,
            parakeet::HOP_LENGTH,
            parakeet::WIN_LENGTH,
            n_mels,
            parakeet::SAMPLE_RATE,
            0.97,
            parakeet::EOU_FMAX,
        );
        let total_mel_frames = features.len() / n_mels;
        tracing::info!("Streaming: {total_mel_frames} mel frames (extracted from full audio)");

        // Chunk mel features and feed through streaming encoder.
        let mel_chunk_size = self.chunk_preset.mel_frames();
        let t0 = std::time::Instant::now();
        for chunk_start in (0..total_mel_frames).step_by(mel_chunk_size) {
            let chunk_end = (chunk_start + mel_chunk_size).min(total_mel_frames);
            let chunk_frames = chunk_end - chunk_start;
            let feat_start = chunk_start * n_mels;
            let feat_end = chunk_end * n_mels;
            let chunk_features = &features[feat_start..feat_end];

            let mel_chunk =
                Tensor::from_slice(chunk_features, (1, chunk_frames, n_mels), &device)?;

            self.process_mel_chunk(&mel_chunk)?;
        }

        let inference_elapsed = t0.elapsed();

        let text = self.get_text()?;
        let total_elapsed = total_start.elapsed();
        let rtf = total_elapsed.as_secs_f64() / audio_duration_s;

        tracing::info!(
            "Streaming transcription: {inference_elapsed:.2?} inference | RTF: {rtf:.3} | tokens: {} | audio={audio_duration_s:.2}s | mel_chunks={}",
            self.tokens.len(),
            (total_mel_frames + mel_chunk_size - 1) / mel_chunk_size,
        );

        Ok(TranscriptionResult { text })
    }

    pub fn decoder_hidden_size(&self) -> usize {
        self.model.decoder_hidden_size()
    }

    pub fn chunk_preset(&self) -> ChunkPreset {
        self.chunk_preset
    }

    /// Switch to a different chunk preset. Takes effect on the next transcribe/process call.
    pub fn set_chunk_preset(&mut self, preset: ChunkPreset) {
        self.chunk_preset = preset;
        self.model.set_chunk_preset(preset);
    }

    /// Transcribe using the offline (non-streaming) encoder path.
    /// Useful for validating model weights independently of streaming logic.
    pub fn transcribe_offline(&mut self, wav_input: &[u8]) -> anyhow::Result<TranscriptionResult> {
        let device = Device::Cpu;
        self.reset()?;

        let mut wav_input = std::io::Cursor::new(wav_input);
        let wav_reader = hound::WavReader::new(&mut wav_input)?;
        let spec = wav_reader.spec();

        let pcm_data: Vec<f32> = match spec.sample_format {
            hound::SampleFormat::Float => wav_reader
                .into_samples::<f32>()
                .collect::<Result<Vec<_>, _>>()?,
            hound::SampleFormat::Int => wav_reader
                .into_samples::<i16>()
                .map(|s| s.map(|s| s as f32 / 32768.0))
                .collect::<Result<Vec<_>, _>>()?,
        };

        let pcm_data = if spec.channels > 1 {
            pcm_data
                .chunks(spec.channels as usize)
                .map(|chunk| chunk[0])
                .collect()
        } else {
            pcm_data
        };

        let n_mels = self.config.encoder_config.num_mel_bins;
        let features = audio::extract_features_eou(
            &pcm_data,
            parakeet::N_FFT,
            parakeet::HOP_LENGTH,
            parakeet::WIN_LENGTH,
            n_mels,
            parakeet::SAMPLE_RATE,
            0.97,
            parakeet::EOU_FMAX,
        );
        let num_frames = features.len() / n_mels;
        tracing::info!("Offline: {num_frames} mel frames");

        let features = Tensor::from_vec(features, (1, num_frames, n_mels), &device)?;

        let t0 = std::time::Instant::now();
        let encoder_out = self.model.encode_full(&features)?;
        let enc_elapsed = t0.elapsed();
        let enc_frames = encoder_out.dim(1)?;
        tracing::info!("Offline encode: {enc_elapsed:.2?} ({enc_frames} frames)");

        // Greedy RNNT decode
        let t0 = std::time::Instant::now();
        for t in 0..enc_frames {
            let frame = encoder_out.narrow(1, t, 1)?.squeeze(1)?;
            for _ in 0..5 {
                let (logits, h_new, c_new) = self.model.decode_step(
                    &frame,
                    self.last_token,
                    &self.decoder_h,
                    &self.decoder_c,
                )?;
                let max_idx: u32 = logits.argmax(0)?.to_scalar()?;

                if max_idx == self.blank_id || max_idx as usize >= self.config.vocab_size {
                    break;
                }
                self.decoder_h = h_new;
                self.decoder_c = c_new;
                self.last_token = max_idx;
                self.tokens.push(max_idx);
            }
        }
        let dec_elapsed = t0.elapsed();
        tracing::info!("Offline decode: {dec_elapsed:.2?} ({} tokens)", self.tokens.len());

        let text = self.get_text()?;
        Ok(TranscriptionResult { text })
    }
}
