use anyhow::Error as E;
use candle_core::{Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::parakeet::{self, audio, eou::EouModel, Config};
use tokenizers::Tokenizer;

pub struct EouDecoder {
    model: EouModel,
    tokenizer: Tokenizer,
    config: Config,
    blank_id: u32,
    eou_id: u32,
}

pub struct EouModelData {
    pub weights: Vec<u8>,
    pub tokenizer: Vec<u8>,
    pub config: Vec<u8>,
}

pub struct TranscriptionResult {
    pub text: String,
}

impl EouDecoder {
    pub fn load(md: EouModelData) -> anyhow::Result<Self> {
        let device = Device::Cpu;
        let tokenizer = Tokenizer::from_bytes(&md.tokenizer).map_err(E::msg)?;
        let config: Config = serde_json::from_slice(&md.config)?;
        let vb = VarBuilder::from_buffered_safetensors(md.weights, parakeet::DTYPE, &device)?;
        let model = EouModel::load(vb, &config)?;

        // blank_id = vocab_size (last token in embedding table)
        let blank_id = config.pad_token_id;
        let eou_id = config.eou_token_id.unwrap_or(1024);

        tracing::info!(
            "EOU model: vocab={}, blank={}, eou={}, enc_hidden={}, dec_hidden={}",
            config.vocab_size,
            blank_id,
            eou_id,
            config.encoder_config.hidden_size,
            config.decoder_hidden_size,
        );

        Ok(Self {
            model,
            tokenizer,
            config,
            blank_id,
            eou_id,
        })
    }

    /// Transcribe an entire WAV file (offline mode).
    /// Encodes the full audio, then greedily decodes all encoder frames.
    pub fn transcribe(&self, wav_input: &[u8]) -> anyhow::Result<TranscriptionResult> {
        let total_start = std::time::Instant::now();
        let device = Device::Cpu;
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

        // Extract 128-mel features (no normalization)
        let t0 = std::time::Instant::now();
        let features = if let Ok(mel_path) = std::env::var("MEL_OVERRIDE") {
            // Load precomputed mel from raw float32 binary file (T * n_mels floats)
            let mel_bytes = std::fs::read(&mel_path)?;
            let features: Vec<f32> = mel_bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect();
            tracing::info!("Loaded mel override from {mel_path}: {} floats", features.len());
            features
        } else {
            audio::extract_features_eou(
                &pcm_data,
                parakeet::N_FFT,
                parakeet::HOP_LENGTH,
                parakeet::WIN_LENGTH,
                parakeet::EOU_N_MELS,
                parakeet::SAMPLE_RATE,
                0.97,
                parakeet::EOU_FMAX,
            )
        };
        let mel_elapsed = t0.elapsed();
        let num_frames = features.len() / parakeet::EOU_N_MELS;
        tracing::info!("Mel extraction: {mel_elapsed:.2?} ({num_frames} frames)");

        // Wrap as tensor: (1, T, n_mels)
        let features =
            Tensor::from_vec(features, (1, num_frames, parakeet::EOU_N_MELS), &device)?;

        // Encode: (1, T, n_mels) -> (1, T', hidden_size)
        let t0 = std::time::Instant::now();
        let encoder_out = self.model.encode(&features)?;
        let enc_elapsed = t0.elapsed();
        let enc_frames = encoder_out.dim(1)?;
        tracing::info!("Encode: {enc_elapsed:.2?} ({enc_frames} frames)");

        // Greedy RNNT decode
        let t0 = std::time::Instant::now();
        let text = self.greedy_decode(&encoder_out)?;
        let dec_elapsed = t0.elapsed();
        tracing::info!("Decode: {dec_elapsed:.2?}");

        let total_elapsed = total_start.elapsed();
        let rtf = total_elapsed.as_secs_f64() / audio_duration_s;
        tracing::info!(
            "Total: {total_elapsed:.2?} | RTF: {rtf:.3} (audio={audio_duration_s:.2}s)"
        );

        Ok(TranscriptionResult { text })
    }

    /// Greedy RNNT decode: for each encoder frame, emit up to 5 tokens.
    fn greedy_decode(&self, encoder_out: &Tensor) -> anyhow::Result<String> {
        let device = encoder_out.device();
        let enc_frames = encoder_out.dim(1)?;
        let dec_hidden = self.model.decoder_hidden_size();

        // Initialize LSTM state
        let mut h = Tensor::zeros((1, dec_hidden), candle_core::DType::F32, device)?;
        let mut c = Tensor::zeros((1, dec_hidden), candle_core::DType::F32, device)?;
        let mut last_token = self.blank_id;

        let mut all_tokens: Vec<u32> = Vec::new();
        let mut blank_count = 0u32;

        for t in 0..enc_frames {
            // Extract single encoder frame: (1, hidden) from (1, T', hidden)
            let frame = encoder_out.narrow(1, t, 1)?.squeeze(1)?; // (1, hidden)

            // Log first few frames for debugging
            if t < 3 {
                let frame_data: Vec<f32> = frame.flatten_all()?.to_vec1()?;
                let norm: f32 = frame_data.iter().map(|x| x * x).sum::<f32>().sqrt();
                tracing::debug!("Frame {t}: norm={norm:.4}, first5={:?}", &frame_data[..5]);
            }

            let mut syms_added = 0;
            while syms_added < 5 {
                let (logits, h_new, c_new) =
                    self.model.decode_step(&frame, last_token, &h, &c)?;

                // argmax
                let max_idx: u32 = logits.argmax(0)?.to_scalar()?;

                // Log first few decode steps
                if t < 3 && syms_added == 0 {
                    let logit_data: Vec<f32> = logits.to_vec1()?;
                    let top5: Vec<(usize, f32)> = {
                        let mut indexed: Vec<_> = logit_data.iter().enumerate().map(|(i,&v)| (i, v)).collect();
                        indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
                        indexed.into_iter().take(5).collect()
                    };
                    tracing::debug!("Frame {t} logits top5: {top5:?}");
                }

                // Blank or out-of-vocab: advance to next encoder frame
                if max_idx == self.blank_id || max_idx as usize >= self.config.vocab_size {
                    blank_count += 1;
                    break;
                }

                // EOU token: stop decoding
                if max_idx == self.eou_id {
                    tracing::info!("EOU detected at frame {t}");
                    break;
                }

                // Emit token, update state
                h = h_new;
                c = c_new;
                last_token = max_idx;
                all_tokens.push(max_idx);
                syms_added += 1;
            }
        }

        tracing::info!(
            "Decoded {} tokens from {} frames ({} blanks)",
            all_tokens.len(),
            enc_frames,
            blank_count
        );

        let text = self
            .tokenizer
            .decode(&all_tokens, true)
            .map_err(E::msg)?;

        Ok(text)
    }
}
