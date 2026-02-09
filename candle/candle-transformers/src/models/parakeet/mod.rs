pub mod audio;
pub mod eou;
pub mod model;
pub mod streaming;

pub use streaming::ChunkPreset;

use serde::Deserialize;

// Audio preprocessing constants
pub const SAMPLE_RATE: usize = 16000;
pub const N_FFT: usize = 512;
pub const HOP_LENGTH: usize = 160;
pub const WIN_LENGTH: usize = 400;
pub const N_MELS: usize = 80;

// EOU audio constants
pub const EOU_N_MELS: usize = 128;
pub const EOU_FMAX: f64 = 8000.0;

// CTC constants
pub const BLANK_TOKEN_ID: u32 = 1024;
pub const VOCAB_SIZE: usize = 1025;

// Model dtype
pub const DTYPE: candle::DType = candle::DType::F32;

#[derive(Debug, Clone, Deserialize)]
pub struct EncoderConfig {
    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_num_hidden_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_num_attention_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "default_intermediate_size")]
    pub intermediate_size: usize,
    #[serde(default = "default_conv_kernel_size")]
    pub conv_kernel_size: usize,
    #[serde(default = "default_subsampling_factor")]
    pub subsampling_factor: usize,
    #[serde(default = "default_subsampling_conv_channels")]
    pub subsampling_conv_channels: usize,
    #[serde(default = "default_num_mel_bins")]
    pub num_mel_bins: usize,
    #[serde(default = "default_subsampling_conv_kernel_size")]
    pub subsampling_conv_kernel_size: usize,
    #[serde(default = "default_subsampling_conv_stride")]
    pub subsampling_conv_stride: usize,
    #[serde(default = "default_max_position_embeddings")]
    pub max_position_embeddings: usize,
    /// Attention context size [left, right]. [-1, -1] means full context.
    #[serde(default = "default_att_context_size")]
    pub att_context_size: [i64; 2],
    /// Per-layer-group attention context sizes for streaming models.
    /// e.g. [[70,13],[70,6],[70,1],[70,0]] — 4 groups, layers split evenly.
    #[serde(default)]
    pub att_context_size_groups: Option<Vec<[i64; 2]>>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    #[serde(default = "default_vocab_size")]
    pub vocab_size: usize,
    #[serde(default = "default_pad_token_id")]
    pub pad_token_id: u32,
    #[serde(default)]
    pub encoder_config: EncoderConfig,
    /// Whether this model supports cache-aware streaming inference.
    #[serde(default)]
    pub streaming: bool,
    // EOU-specific fields
    #[serde(default)]
    pub eou_token_id: Option<u32>,
    #[serde(default = "default_decoder_hidden_size")]
    pub decoder_hidden_size: usize,
    #[serde(default = "default_joint_hidden_size")]
    pub joint_hidden_size: usize,
    /// Number of LSTM layers in the RNNT decoder prediction network.
    #[serde(default = "default_decoder_rnn_layers")]
    pub decoder_rnn_layers: usize,
}

fn default_hidden_size() -> usize { 1024 }
fn default_num_hidden_layers() -> usize { 24 }
fn default_num_attention_heads() -> usize { 8 }
fn default_intermediate_size() -> usize { 4096 }
fn default_conv_kernel_size() -> usize { 9 }
fn default_subsampling_factor() -> usize { 8 }
fn default_subsampling_conv_channels() -> usize { 256 }
fn default_num_mel_bins() -> usize { 80 }
fn default_subsampling_conv_kernel_size() -> usize { 3 }
fn default_subsampling_conv_stride() -> usize { 2 }
fn default_max_position_embeddings() -> usize { 5000 }
fn default_att_context_size() -> [i64; 2] { [-1, -1] }
fn default_vocab_size() -> usize { 1025 }
fn default_pad_token_id() -> u32 { 1024 }
fn default_decoder_hidden_size() -> usize { 640 }
fn default_joint_hidden_size() -> usize { 640 }
fn default_decoder_rnn_layers() -> usize { 1 }

impl Default for EncoderConfig {
    fn default() -> Self {
        Self {
            hidden_size: 1024,
            num_hidden_layers: 24,
            num_attention_heads: 8,
            intermediate_size: 4096,
            conv_kernel_size: 9,
            subsampling_factor: 8,
            subsampling_conv_channels: 256,
            num_mel_bins: 80,
            subsampling_conv_kernel_size: 3,
            subsampling_conv_stride: 2,
            max_position_embeddings: 5000,
            att_context_size: [-1, -1],
            att_context_size_groups: None,
        }
    }
}

impl Default for Config {
    fn default() -> Self {
        Self {
            vocab_size: 1025,
            pad_token_id: 1024,
            encoder_config: EncoderConfig::default(),
            streaming: false,
            eou_token_id: None,
            decoder_hidden_size: 640,
            joint_hidden_size: 640,
            decoder_rnn_layers: 1,
        }
    }
}

impl EncoderConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    /// Get attention context [left, right] for a specific layer index.
    /// If att_context_size_groups is set, layers are split evenly across groups.
    /// Otherwise falls back to the single att_context_size.
    pub fn att_context_for_layer(&self, layer_idx: usize) -> [i64; 2] {
        match &self.att_context_size_groups {
            Some(groups) if !groups.is_empty() => {
                let layers_per_group = self.num_hidden_layers / groups.len();
                let group_idx = (layer_idx / layers_per_group).min(groups.len() - 1);
                groups[group_idx]
            }
            _ => self.att_context_size,
        }
    }
}
