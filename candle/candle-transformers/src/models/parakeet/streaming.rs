//! Cache-aware streaming FastConformer encoder for Nemotron-style models.
//!
//! Wraps the existing EOU encoder components (FeedForward, ConvolutionModule,
//! RelativeAttention, EncoderBlock, Subsampling) and adds cache-aware forward
//! methods that process one chunk at a time with persistent per-layer caches.
//!
//! Reference: arXiv:2312.17279 (Cache-aware Streaming Conformer)

use candle::{Device, Result, Tensor};
use candle_nn::{Module, VarBuilder};

use super::eou::{
    ConvolutionModule, EncoderBlock, RelPositionalEncoding, RnntDecoder, Subsampling, glu,
};
use super::{Config, EncoderConfig, SAMPLE_RATE};

// ---------------------------------------------------------------------------
// ChunkPreset — model-card chunk size presets (80ms–1120ms)
// ---------------------------------------------------------------------------

/// Chunk size presets from the Nemotron model card.
///
/// Each preset maps to a specific mel frame count and latency.
/// Larger chunks use more right context layers, improving quality at the cost of latency.
///
/// | Preset   | Latency | Mel Frames | Encoder Frames | Max Right Ctx |
/// |----------|---------|------------|----------------|---------------|
/// | UltraLow | 80ms    | 8          | 1              | 0 (causal)    |
/// | Low      | 160ms   | 16         | 2              | 1             |
/// | Medium   | 560ms   | 56         | 7              | 6             |
/// | High     | 1120ms  | 112        | 14             | 13 (all)      |
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChunkPreset {
    /// 80ms — causal only, lowest latency, most degraded quality.
    UltraLow,
    /// 160ms — 1-frame right context.
    Low,
    /// 560ms — 6-frame right context, good quality/latency tradeoff.
    Medium,
    /// 1120ms — full 13-frame right context, best quality.
    High,
}

impl ChunkPreset {
    /// Number of mel spectrogram frames per chunk.
    pub fn mel_frames(self) -> usize {
        match self {
            Self::UltraLow => 8,
            Self::Low => 16,
            Self::Medium => 56,
            Self::High => 112,
        }
    }

    /// Expected encoder frames per chunk after 8x subsampling.
    pub fn encoder_frames(self) -> usize {
        match self {
            Self::UltraLow => 1,
            Self::Low => 2,
            Self::Medium => 7,
            Self::High => 14,
        }
    }

    /// Latency in milliseconds (10ms per mel frame).
    pub fn latency_ms(self) -> usize {
        match self {
            Self::UltraLow => 80,
            Self::Low => 160,
            Self::Medium => 560,
            Self::High => 1120,
        }
    }

    /// Number of PCM samples (16kHz) per chunk.
    pub fn pcm_samples(self) -> usize {
        SAMPLE_RATE * self.latency_ms() / 1000
    }

    /// Parse from a human-readable name (case-insensitive).
    /// Accepts: "80ms", "ultralow", "160ms", "low", "560ms", "medium", "1120ms", "high".
    pub fn from_str_name(s: &str) -> Option<Self> {
        match s.to_lowercase().as_str() {
            "80ms" | "ultralow" | "ultra_low" | "ultra-low" => Some(Self::UltraLow),
            "160ms" | "low" => Some(Self::Low),
            "560ms" | "medium" => Some(Self::Medium),
            "1120ms" | "high" => Some(Self::High),
            _ => None,
        }
    }
}

impl std::fmt::Display for ChunkPreset {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UltraLow => write!(f, "80ms (ultra-low latency)"),
            Self::Low => write!(f, "160ms (low latency)"),
            Self::Medium => write!(f, "560ms (medium latency)"),
            Self::High => write!(f, "1120ms (high quality)"),
        }
    }
}

// ---------------------------------------------------------------------------
// EncoderCache — per-layer activation caches
// ---------------------------------------------------------------------------

/// Per-layer cache for streaming inference.
#[derive(Debug, Clone)]
pub struct LayerCache {
    /// Attention cache: previous hidden states for K/V computation.
    /// Shape: (B, cache_len, hidden) — grows from 0 to att_context_left.
    pub last_channel: Option<Tensor>,
    /// Convolution cache: last kernel-1 frames of depthwise conv input.
    /// Shape: (B, hidden, kernel-1) — fixed size once initialized.
    pub last_time: Option<Tensor>,
}

/// Full encoder cache including subsampling overlap.
#[derive(Debug, Clone)]
pub struct EncoderCache {
    pub layers: Vec<LayerCache>,
    /// Last 7 mel frames from previous chunk for subsampling overlap.
    pub subsampling_overlap: Option<Tensor>,
    /// Number of encoder frames already output (for tracking).
    pub frames_output: usize,
}

impl EncoderCache {
    pub fn new(num_layers: usize) -> Self {
        Self {
            layers: (0..num_layers)
                .map(|_| LayerCache {
                    last_channel: None,
                    last_time: None,
                })
                .collect(),
            subsampling_overlap: None,
            frames_output: 0,
        }
    }

    pub fn reset(&mut self) {
        for layer in &mut self.layers {
            layer.last_channel = None;
            layer.last_time = None;
        }
        self.subsampling_overlap = None;
        self.frames_output = 0;
    }
}

// ---------------------------------------------------------------------------
// StreamingEncoder — cache-aware chunk-by-chunk encoder
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub struct StreamingEncoder {
    subsampling: Subsampling,
    encode_positions: RelPositionalEncoding,
    layers: Vec<EncoderBlock>,
    /// Per-layer attention context [left, right] pairs.
    per_layer_att_context: Vec<[i64; 2]>,
    /// Number of mel frames to overlap for subsampling (kernel-1 * stride^(n-1))
    subsampling_overlap_frames: usize,
    /// If set, trim encoder output to this many frames per chunk.
    /// Handles the extra frame from causal padding in Conv2d subsampling.
    expected_frames_per_chunk: Option<usize>,
}

impl StreamingEncoder {
    pub fn load(vb: VarBuilder, cfg: &EncoderConfig) -> Result<Self> {
        let subsampling = Subsampling::load(vb.pp("subsampling"), cfg)?;
        let encode_positions = RelPositionalEncoding::new(cfg, vb.device())?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(EncoderBlock::load(vb.pp(format!("layers.{i}")), cfg)?);
        }

        // For 3-layer causal subsampling with kernel=3, stride=2:
        // We need to overlap (kernel-1) * stride^(num_subsample_layers-1) = 2*4 = 8? No.
        // Actually NeMo uses: pre_encode keeps last `ceil(kernel/stride)*stride` frames.
        // For CausalConv2dSubsampling with 3 conv layers (8x), overlap = 7 frames.
        let subsampling_overlap_frames = 7;

        // Build per-layer context sizes
        let per_layer_att_context: Vec<[i64; 2]> = (0..cfg.num_hidden_layers)
            .map(|i| cfg.att_context_for_layer(i))
            .collect();

        Ok(Self {
            subsampling,
            encode_positions,
            layers,
            per_layer_att_context,
            subsampling_overlap_frames,
            expected_frames_per_chunk: None,
        })
    }

    /// Process a single mel chunk through the streaming encoder.
    ///
    /// `mel_chunk`: (1, T_mel, n_mels) — mel features for this chunk.
    /// `cache`: mutable encoder cache, updated in place.
    ///
    /// Returns: (1, T_enc, hidden) — encoder output for this chunk only.
    pub fn forward_chunk(
        &self,
        mel_chunk: &Tensor,
        cache: &mut EncoderCache,
    ) -> Result<Tensor> {
        let device = mel_chunk.device();
        let dtype = mel_chunk.dtype();

        // --- Subsampling with overlap ---
        let sub_input = match &cache.subsampling_overlap {
            Some(overlap) => {
                // Prepend overlap frames from previous chunk
                Tensor::cat(&[overlap, mel_chunk], 1)?
            }
            None => mel_chunk.clone(),
        };

        // Save last overlap_frames mel frames for next chunk
        let mel_t = mel_chunk.dim(1)?;
        let overlap = self.subsampling_overlap_frames;
        if mel_t >= overlap {
            cache.subsampling_overlap =
                Some(mel_chunk.narrow(1, mel_t - overlap, overlap)?);
        } else {
            // Chunk smaller than overlap — keep what we have
            cache.subsampling_overlap = Some(mel_chunk.clone());
        }

        let mut h = self.subsampling.forward(&sub_input)?;

        // If we had overlap, drop the frames that correspond to re-encoded overlap.
        // With 8x subsampling and 7 overlap frames: ceil(7/8) = 1 extra frame to drop.
        if cache.frames_output > 0 {
            let total_sub_frames = h.dim(1)?;
            // Number of subsampled frames from the overlap region
            let overlap_sub_frames = (overlap + 7) / 8; // ceil(overlap / subsampling_factor)
            if total_sub_frames > overlap_sub_frames {
                h = h.narrow(1, overlap_sub_frames, total_sub_frames - overlap_sub_frames)?;
            }
        }

        // Trim extra encoder frames from causal padding in Conv2d subsampling.
        // The first chunk always produces 1 extra frame; subsequent chunks may too
        // for small mel chunk sizes. Keep the last N (newest) frames.
        if let Some(expected) = self.expected_frames_per_chunk {
            let actual = h.dim(1)?;
            if actual > expected {
                h = h.narrow(1, actual - expected, expected)?;
            }
        }

        let chunk_len = h.dim(1)?;
        if chunk_len == 0 {
            return Ok(h);
        }

        // Process through each encoder block with caches
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let lc = &cache.layers[layer_idx];
            let [att_left, att_right] = self.per_layer_att_context[layer_idx];

            // Determine t_kv for this layer
            let cache_len = match &lc.last_channel {
                Some(c) => c.dim(1)?,
                None => 0,
            };
            let t_kv = cache_len + chunk_len;

            // Generate positional encoding for t_kv length
            let pos_embed = self.encode_positions.forward(t_kv, dtype, device)?;

            // --- FF1 (stateless) ---
            let xs = (&h
                + (layer
                    .feed_forward1
                    .forward(&layer.norm_feed_forward1.forward(&h)?)?
                    * 0.5)?)?;

            // --- Self-attention with cache ---
            let normed = layer.norm_self_att.forward(&xs)?;

            // Build K/V source: cat(cache, normed_chunk)
            let kv_src = match &lc.last_channel {
                Some(cached) => Tensor::cat(&[cached, &normed], 1)?,
                None => normed.clone(),
            };

            // Create streaming attention mask: limit right context within the chunk.
            // Queries are chunk positions [0..chunk_len), keys are [0..cache_len+chunk_len).
            // For cache positions (j < cache_len): always attend.
            // For chunk positions (j >= cache_len): attend only if j_chunk <= i + right_context.
            let att_mask = if att_right >= 0 && (chunk_len as i64) > att_right {
                let mut mask_data = vec![0u8; chunk_len * t_kv];
                for i in 0..chunk_len {
                    for j in cache_len..t_kv {
                        let j_chunk = j - cache_len;
                        if j_chunk as i64 > i as i64 + att_right {
                            mask_data[i * t_kv + j] = 1;
                        }
                    }
                }
                Some(Tensor::from_vec(mask_data, (1, chunk_len, t_kv), device)?)
            } else {
                None
            };

            let attn_out =
                layer
                    .self_attn
                    .forward_qkv(&normed, &kv_src, &pos_embed, att_mask.as_ref())?;
            let xs = (&xs + attn_out)?;

            // Update attention cache: keep last att_left frames of the *pre-attention* hidden states
            let new_cache_src = kv_src;
            let new_channel_cache = if att_left > 0 {
                let src_len = new_cache_src.dim(1)?;
                let keep = (att_left as usize).min(src_len);
                Some(new_cache_src.narrow(1, src_len - keep, keep)?)
            } else {
                // att_left == -1 means unlimited context (keep everything)
                Some(new_cache_src)
            };

            // --- Convolution with cache ---
            // Cache stores post-pointwise+GLU values (B, C, kernel-1) for the depthwise conv.
            let conv_input = layer.norm_conv.forward(&xs)?;
            let (conv_out, new_time_cache) = self.conv_forward_with_cache(
                &layer.conv,
                &conv_input,
                &lc.last_time,
            )?;
            let xs = (&xs + conv_out)?;

            // --- FF2 (stateless) ---
            let xs = (&xs
                + (layer
                    .feed_forward2
                    .forward(&layer.norm_feed_forward2.forward(&xs)?)?
                    * 0.5)?)?;

            h = layer.norm_out.forward(&xs)?;

            // Store updated caches
            cache.layers[layer_idx].last_channel = new_channel_cache;
            cache.layers[layer_idx].last_time = new_time_cache;
        }

        cache.frames_output += chunk_len;
        Ok(h)
    }

    /// Convolution forward with cache.
    /// Cache stores post-pointwise+GLU values (B, C, kernel-1).
    /// Returns (output, new_cache).
    fn conv_forward_with_cache(
        &self,
        conv: &ConvolutionModule,
        xs: &Tensor,
        time_cache: &Option<Tensor>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        // Input: (B, T, C) -> transpose to (B, C, T) for Conv1d
        let xs_t = xs.transpose(1, 2)?;
        let xs_t = conv.pointwise_conv1.forward(&xs_t)?;
        let xs_t = glu(&xs_t, 1)?;

        // Prepend cache or zero-pad for the depthwise conv.
        // Cache has shape (B, C, cache_len), xs_t has shape (B, C, T).
        // We need exactly `pad` (= kernel-1) frames prepended so that
        // depthwise conv output length == T (matching the residual add).
        let pad = conv.causal_pad_left; // kernel - 1
        let padded = match time_cache {
            Some(cache) => {
                let cache_t = cache.dim(2)?;
                if cache_t >= pad {
                    // Full cache: use last `pad` frames
                    let trimmed = cache.narrow(2, cache_t - pad, pad)?;
                    Tensor::cat(&[&trimmed, &xs_t], 2)?
                } else {
                    // Partial cache: zero-pad the remaining left side
                    let zeros_needed = pad - cache_t;
                    let xs_t = xs_t.pad_with_zeros(2, zeros_needed, 0)?;
                    Tensor::cat(&[cache, &xs_t], 2)?
                }
            }
            None => {
                // First chunk: zero-pad (same as offline)
                xs_t.pad_with_zeros(2, pad, 0)?
            }
        };

        // Save last kernel-1 frames of post-GLU output for next chunk's cache
        let t = xs_t.dim(2)?;
        let new_cache = if t >= pad {
            Some(xs_t.narrow(2, t - pad, pad)?)
        } else {
            // Chunk smaller than kernel-1: concat with existing cache
            match time_cache {
                Some(existing) => {
                    let combined = Tensor::cat(&[existing, &xs_t], 2)?;
                    let total = combined.dim(2)?;
                    if total >= pad {
                        Some(combined.narrow(2, total - pad, pad)?)
                    } else {
                        Some(combined)
                    }
                }
                None => Some(xs_t.clone()),
            }
        };

        let xs_t = conv.depthwise_conv.forward(&padded)?;
        // LayerNorm expects (*, C)
        let xs_t = xs_t.transpose(1, 2)?;
        let xs_t = conv.norm.forward(&xs_t)?;
        let xs_t = xs_t.transpose(1, 2)?;
        let xs_t = xs_t.silu()?;
        let xs_t = conv.pointwise_conv2.forward(&xs_t)?;
        Ok((xs_t.transpose(1, 2)?, new_cache))
    }
}

// ---------------------------------------------------------------------------
// StreamingModel — public API combining encoder + RNNT decoder
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub struct StreamingModel {
    encoder: StreamingEncoder,
    decoder: RnntDecoder,
    config: Config,
}

impl StreamingModel {
    pub fn load(vb: VarBuilder, cfg: &Config) -> Result<Self> {
        let encoder = StreamingEncoder::load(vb.pp("encoder"), &cfg.encoder_config)?;
        let decoder = RnntDecoder::load(vb.pp("decoder"), cfg)?;
        Ok(Self {
            encoder,
            decoder,
            config: cfg.clone(),
        })
    }

    /// Create a new encoder cache for streaming inference.
    pub fn new_cache(&self) -> EncoderCache {
        EncoderCache::new(self.config.encoder_config.num_hidden_layers)
    }

    /// Process one mel chunk through the encoder with cache.
    /// Returns encoder output for this chunk: (1, T_enc, hidden).
    pub fn encode_chunk(
        &self,
        mel_chunk: &Tensor,
        cache: &mut EncoderCache,
    ) -> Result<Tensor> {
        self.encoder.forward_chunk(mel_chunk, cache)
    }

    /// Run one RNNT decoder step.
    pub fn decode_step(
        &self,
        encoder_frame: &Tensor,
        last_token: u32,
        h: &Tensor,
        c: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        self.decoder.forward_step(encoder_frame, last_token, h, c)
    }

    pub fn decoder_hidden_size(&self) -> usize {
        self.decoder.lstm.hidden_size
    }

    pub fn blank_id(&self) -> u32 {
        self.config.pad_token_id
    }

    pub fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    /// Configure the encoder for a specific chunk size preset.
    /// Enables frame trimming to produce the expected number of encoder frames per chunk.
    pub fn set_chunk_preset(&mut self, preset: ChunkPreset) {
        self.encoder.expected_frames_per_chunk = Some(preset.encoder_frames());
    }

    /// Clear chunk preset (disable frame trimming).
    pub fn clear_chunk_preset(&mut self) {
        self.encoder.expected_frames_per_chunk = None;
    }

    /// Encode full audio (non-streaming, for offline/validation).
    /// Processes all mel frames at once without caching.
    pub fn encode_full(&self, features: &Tensor) -> Result<Tensor> {
        let mut h = self.encoder.subsampling.forward(features)?;
        let seq_len = h.dim(1)?;
        let pos_embed =
            self.encoder
                .encode_positions
                .forward(seq_len, h.dtype(), h.device())?;

        for (layer_idx, layer) in self.encoder.layers.iter().enumerate() {
            let att_mask =
                Self::create_att_mask_for_layer(
                    &self.encoder.per_layer_att_context[layer_idx],
                    seq_len,
                    h.device(),
                )?;
            h = layer.forward(&h, &pos_embed, att_mask.as_ref())?;
        }
        Ok(h)
    }

    fn create_att_mask_for_layer(
        context: &[i64; 2],
        seq_len: usize,
        device: &Device,
    ) -> Result<Option<Tensor>> {
        let [left, right] = *context;
        if left < 0 && right < 0 {
            return Ok(None);
        }
        let mut mask_data = vec![0u8; seq_len * seq_len];
        for i in 0..seq_len {
            for j in 0..seq_len {
                let in_window = (left < 0 || j as i64 >= i as i64 - left)
                    && (right < 0 || j as i64 <= i as i64 + right);
                if !in_window {
                    mask_data[i * seq_len + j] = 1;
                }
            }
        }
        let mask = Tensor::from_vec(mask_data, (1, seq_len, seq_len), device)?;
        Ok(Some(mask))
    }
}
