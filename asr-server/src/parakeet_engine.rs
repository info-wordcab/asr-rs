use anyhow::Error as E;
use candle_core::{Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::parakeet::{self, audio, model::ParakeetForCTC, Config};
use tokenizers::Tokenizer;

pub struct ParakeetDecoder {
    model: ParakeetForCTC,
    tokenizer: Tokenizer,
    config: Config,
}

pub struct ParakeetModelData {
    pub weights: Vec<u8>,
    pub tokenizer: Vec<u8>,
    pub config: Vec<u8>,
}

pub struct TranscriptionResult {
    pub text: String,
}

impl ParakeetDecoder {
    pub fn load(md: ParakeetModelData) -> anyhow::Result<Self> {
        let device = Device::Cpu;
        let tokenizer = Tokenizer::from_bytes(&md.tokenizer).map_err(E::msg)?;
        let config: Config = serde_json::from_slice(&md.config)?;
        let vb = VarBuilder::from_buffered_safetensors(md.weights, parakeet::DTYPE, &device)?;
        let model = ParakeetForCTC::load(vb, &config)?;

        Ok(Self {
            model,
            tokenizer,
            config,
        })
    }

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

        // If stereo, take first channel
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

        // Extract mel features: returns (T, n_mels) row-major
        let t0 = std::time::Instant::now();
        let features = audio::extract_features(
            &pcm_data,
            parakeet::N_FFT,
            parakeet::HOP_LENGTH,
            parakeet::WIN_LENGTH,
            parakeet::N_MELS,
            parakeet::SAMPLE_RATE,
            0.97,
        );
        let mel_elapsed = t0.elapsed();
        let num_frames = features.len() / parakeet::N_MELS;
        tracing::info!("Mel extraction: {mel_elapsed:.2?} ({num_frames} frames)");

        // Wrap as tensor: (1, T, n_mels)
        let features =
            Tensor::from_vec(features, (1, num_frames, parakeet::N_MELS), &device)?;

        // Forward pass: (1, T, n_mels) -> (1, T', vocab_size)
        let t0 = std::time::Instant::now();
        let logits = self.model.forward(&features)?;
        let fwd_elapsed = t0.elapsed();
        tracing::info!("Forward pass: {fwd_elapsed:.2?} (logits {:?})", logits.dims());

        // CTC decode: argmax -> collapse -> remove blanks -> tokenizer.decode
        let t0 = std::time::Instant::now();
        let text = self.ctc_decode(&logits)?;
        let decode_elapsed = t0.elapsed();
        tracing::info!("CTC decode: {decode_elapsed:.2?}");

        let total_elapsed = total_start.elapsed();
        let rtf = total_elapsed.as_secs_f64() / audio_duration_s;
        tracing::info!(
            "Total: {total_elapsed:.2?} | RTF: {rtf:.3} (audio={audio_duration_s:.2}s)"
        );

        Ok(TranscriptionResult { text })
    }

    fn ctc_decode(&self, logits: &Tensor) -> anyhow::Result<String> {
        // logits: (1, T', vocab_size)
        let logits = logits.squeeze(0)?; // (T', vocab_size)
        let predictions = logits.argmax(1)?; // (T',)
        let predictions: Vec<u32> = predictions.to_vec1()?;

        // CTC collapse: remove consecutive duplicates, then remove blanks
        let mut collapsed = Vec::new();
        let mut prev: Option<u32> = None;
        let blank_id = self.config.pad_token_id;

        for &token_id in &predictions {
            if token_id == blank_id {
                prev = Some(token_id);
                continue;
            }
            if Some(token_id) != prev {
                collapsed.push(token_id);
            }
            prev = Some(token_id);
        }

        let text = self
            .tokenizer
            .decode(&collapsed, true)
            .map_err(E::msg)?;

        Ok(text)
    }
}
