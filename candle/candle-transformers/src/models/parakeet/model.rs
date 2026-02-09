use candle::{DType, Device, Result, Tensor, D};
use candle_nn::{
    batch_norm, conv1d, conv2d, layer_norm, linear, linear_no_bias, BatchNorm, BatchNormConfig,
    Conv1d, Conv1dConfig, Conv2d, Conv2dConfig, LayerNorm, Linear, Module, ModuleT, VarBuilder,
};

use super::EncoderConfig;

// ---------------------------------------------------------------------------
// FeedForward (SiLU activation)
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub struct FeedForward {
    linear1: Linear,
    linear2: Linear,
}

impl FeedForward {
    pub fn load(vb: VarBuilder, cfg: &EncoderConfig) -> Result<Self> {
        let linear1 = linear(cfg.hidden_size, cfg.intermediate_size, vb.pp("linear1"))?;
        let linear2 = linear(cfg.intermediate_size, cfg.hidden_size, vb.pp("linear2"))?;
        Ok(Self { linear1, linear2 })
    }
}

impl Module for FeedForward {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        xs.apply(&self.linear1)?.silu()?.apply(&self.linear2)
    }
}

// ---------------------------------------------------------------------------
// ConvolutionModule (Conformer convolution with GLU, BatchNorm)
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub struct ConvolutionModule {
    pointwise_conv1: Conv1d,
    depthwise_conv: Conv1d,
    norm: BatchNorm,
    pointwise_conv2: Conv1d,
}

impl ConvolutionModule {
    pub fn load(vb: VarBuilder, cfg: &EncoderConfig) -> Result<Self> {
        let channels = cfg.hidden_size;
        let kernel_size = cfg.conv_kernel_size;
        let padding = (kernel_size - 1) / 2;

        let pointwise_conv1 = conv1d(
            channels,
            2 * channels,
            1,
            Conv1dConfig::default(),
            vb.pp("pointwise_conv1"),
        )?;

        let depthwise_conv = conv1d(
            channels,
            channels,
            kernel_size,
            Conv1dConfig {
                padding,
                groups: channels,
                ..Default::default()
            },
            vb.pp("depthwise_conv"),
        )?;

        let norm = batch_norm(channels, BatchNormConfig::default(), vb.pp("norm"))?;

        let pointwise_conv2 = conv1d(
            channels,
            channels,
            1,
            Conv1dConfig::default(),
            vb.pp("pointwise_conv2"),
        )?;

        Ok(Self {
            pointwise_conv1,
            depthwise_conv,
            norm,
            pointwise_conv2,
        })
    }

    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        // Input: (B, T, C) -> transpose to (B, C, T) for Conv1d
        let xs = xs.transpose(1, 2)?;

        // Pointwise conv1: (B, C, T) -> (B, 2C, T), then GLU -> (B, C, T)
        let xs = self.pointwise_conv1.forward(&xs)?;
        let xs = glu(&xs, 1)?;

        // Depthwise conv + BatchNorm (eval mode) + SiLU
        let xs = self.depthwise_conv.forward(&xs)?;
        let xs = self.norm.forward_t(&xs, false)?;
        let xs = xs.silu()?;

        // Pointwise conv2, then transpose back: (B, C, T) -> (B, T, C)
        let xs = self.pointwise_conv2.forward(&xs)?;
        xs.transpose(1, 2)
    }
}

/// GLU: split tensor along dim into two halves, return first * sigmoid(second)
fn glu(xs: &Tensor, dim: usize) -> Result<Tensor> {
    let chunks = xs.chunk(2, dim)?;
    let a = &chunks[0];
    let b = &chunks[1];
    a.broadcast_mul(&candle_nn::ops::sigmoid(b)?)
}

// ---------------------------------------------------------------------------
// RelPositionalEncoding (sinusoidal relative positions)
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub struct RelPositionalEncoding {
    inv_freq: Tensor,
}

impl RelPositionalEncoding {
    /// Compute inv_freq from config (not stored in safetensors).
    /// inv_freq = 1 / (10000^(arange(0, dim, 2) / dim)) where dim = hidden_size.
    pub fn new(cfg: &EncoderConfig, device: &Device) -> Result<Self> {
        let dim = cfg.hidden_size;
        let inv_freq: Vec<f32> = (0..dim)
            .step_by(2)
            .map(|i| 1.0 / 10000_f32.powf(i as f32 / dim as f32))
            .collect();
        let inv_freq = Tensor::from_vec(inv_freq, (dim / 2,), device)?;
        Ok(Self { inv_freq })
    }

    /// Compute relative positional embeddings for a given sequence length.
    /// Returns tensor of shape (1, 2*seq_len - 1, hidden_size)
    pub fn forward(&self, seq_len: usize, dtype: DType, device: &Device) -> Result<Tensor> {
        // position_ids = arange(seq_len-1, -seq_len, step=-1), length = 2*seq_len - 1
        let start = (seq_len as i64) - 1;
        let end = -(seq_len as i64);
        let position_ids =
            Tensor::arange_step(start, end, -1i64, device)?.to_dtype(DType::F32)?;

        // inv_freq: (hidden_size/2,) -> (hidden_size/2, 1) for matmul
        let inv_freq = self.inv_freq.to_dtype(DType::F32)?;
        let inv_freq = inv_freq.unsqueeze(1)?;
        let position_ids = position_ids.unsqueeze(0)?; // (1, 2Q-1)
        let freqs = inv_freq.matmul(&position_ids)?; // (h/2, 2Q-1)
        let freqs = freqs.t()?; // (2Q-1, h/2)

        // Interleave sin and cos: stack along last dim then reshape
        let sin = freqs.sin()?;
        let cos = freqs.cos()?;
        let pos_embed = Tensor::stack(&[&sin, &cos], D::Minus1)?; // (2Q-1, h/2, 2)
        let hidden_size = self.inv_freq.dim(0)? * 2;
        let pos_len = 2 * seq_len - 1;
        let pos_embed = pos_embed.reshape((pos_len, hidden_size))?; // (2Q-1, H)
        let pos_embed = pos_embed.unsqueeze(0)?; // (1, 2Q-1, H)
        pos_embed.to_dtype(dtype)
    }
}

// ---------------------------------------------------------------------------
// RelativeAttention (Shaw-style with bias_u and bias_v)
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub struct RelativeAttention {
    q_proj: Linear,
    k_proj: Linear,
    v_proj: Linear,
    o_proj: Linear,
    relative_k_proj: Linear,
    bias_u: Tensor,
    bias_v: Tensor,
    num_heads: usize,
    head_dim: usize,
    scale: f64,
}

impl RelativeAttention {
    pub fn load(vb: VarBuilder, cfg: &EncoderConfig) -> Result<Self> {
        let h = cfg.hidden_size;
        let nh = cfg.num_attention_heads;
        let hd = cfg.head_dim();

        let q_proj = linear(h, nh * hd, vb.pp("q_proj"))?;
        let k_proj = linear(h, nh * hd, vb.pp("k_proj"))?;
        let v_proj = linear(h, nh * hd, vb.pp("v_proj"))?;
        let o_proj = linear(nh * hd, h, vb.pp("o_proj"))?;
        let relative_k_proj = linear_no_bias(h, nh * hd, vb.pp("relative_k_proj"))?;

        let bias_u = vb.get((nh, hd), "bias_u")?;
        let bias_v = vb.get((nh, hd), "bias_v")?;

        Ok(Self {
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            relative_k_proj,
            bias_u,
            bias_v,
            num_heads: nh,
            head_dim: hd,
            scale: (hd as f64).powf(-0.5),
        })
    }

    pub fn forward(&self, xs: &Tensor, pos_embed: &Tensor) -> Result<Tensor> {
        let (b, t, _) = xs.dims3()?;

        // Project Q, K, V -> (B, nh, T, hd)
        let q = self
            .q_proj
            .forward(xs)?
            .reshape((b, t, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let k = self
            .k_proj
            .forward(xs)?
            .reshape((b, t, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let v = self
            .v_proj
            .forward(xs)?
            .reshape((b, t, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;

        // bias_u, bias_v: (nh, hd) -> (1, nh, 1, hd)
        let bias_u = self.bias_u.reshape((1, self.num_heads, 1, self.head_dim))?;
        let bias_v = self.bias_v.reshape((1, self.num_heads, 1, self.head_dim))?;

        // Content-to-content: (Q + bias_u) @ K^T -> (B, nh, T, T)
        let q_with_bias_u = q.broadcast_add(&bias_u)?;
        let matrix_ac = q_with_bias_u.matmul(&k.t()?)?;

        // Relative position: (Q + bias_v) @ pos_K^T -> rel_shift -> (B, nh, T, T)
        let q_with_bias_v = q.broadcast_add(&bias_v)?;
        let rel_k = self.relative_k_proj.forward(pos_embed)?; // (1, 2T-1, nh*hd)
        let pos_len = rel_k.dim(1)?;
        let rel_k = rel_k
            .reshape((b, pos_len, self.num_heads, self.head_dim))?
            .permute((0, 2, 3, 1))?; // (B, nh, hd, 2T-1)

        let matrix_bd = q_with_bias_v.matmul(&rel_k)?; // (B, nh, T, 2T-1)
        let matrix_bd = Self::rel_shift(&matrix_bd)?;
        let matrix_bd = matrix_bd.narrow(D::Minus1, 0, t)?; // (B, nh, T, T)

        // Combined scores: (matrix_ac + matrix_bd) * scale
        let attn_scores = ((matrix_ac + matrix_bd)? * self.scale)?;
        let attn_weights = candle_nn::ops::softmax_last_dim(&attn_scores)?;
        let attn_output = attn_weights.matmul(&v)?; // (B, nh, T, hd)

        // Reshape back: (B, T, H)
        let attn_output = attn_output
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, t, ()))?;
        self.o_proj.forward(&attn_output)
    }

    /// Relative position shift (Shaw et al., Appendix B of arXiv:1901.02860)
    fn rel_shift(xs: &Tensor) -> Result<Tensor> {
        let (b, nh, t, p) = xs.dims4()?;
        let xs = xs.pad_with_zeros(D::Minus1, 1, 0)?; // (B, nh, T, P+1)
        let xs = xs.reshape((b, nh, p + 1, t))?; // (B, nh, P+1, T)
        let xs = xs.narrow(2, 1, p)?; // (B, nh, P, T)
        xs.reshape((b, nh, t, p)) // (B, nh, T, P)
    }
}

// ---------------------------------------------------------------------------
// EncoderBlock (Macaron-style Conformer)
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub struct EncoderBlock {
    feed_forward1: FeedForward,
    self_attn: RelativeAttention,
    conv: ConvolutionModule,
    feed_forward2: FeedForward,
    norm_feed_forward1: LayerNorm,
    norm_self_att: LayerNorm,
    norm_conv: LayerNorm,
    norm_feed_forward2: LayerNorm,
    norm_out: LayerNorm,
}

impl EncoderBlock {
    pub fn load(vb: VarBuilder, cfg: &EncoderConfig) -> Result<Self> {
        let h = cfg.hidden_size;
        let eps = 1e-5;

        Ok(Self {
            feed_forward1: FeedForward::load(vb.pp("feed_forward1"), cfg)?,
            self_attn: RelativeAttention::load(vb.pp("self_attn"), cfg)?,
            conv: ConvolutionModule::load(vb.pp("conv"), cfg)?,
            feed_forward2: FeedForward::load(vb.pp("feed_forward2"), cfg)?,
            norm_feed_forward1: layer_norm(h, eps, vb.pp("norm_feed_forward1"))?,
            norm_self_att: layer_norm(h, eps, vb.pp("norm_self_att"))?,
            norm_conv: layer_norm(h, eps, vb.pp("norm_conv"))?,
            norm_feed_forward2: layer_norm(h, eps, vb.pp("norm_feed_forward2"))?,
            norm_out: layer_norm(h, eps, vb.pp("norm_out"))?,
        })
    }

    pub fn forward(&self, xs: &Tensor, pos_embed: &Tensor) -> Result<Tensor> {
        // 1. x = x + 0.5 * ff1(norm_ff1(x))
        let xs = (xs
            + (self
                .feed_forward1
                .forward(&self.norm_feed_forward1.forward(xs)?)?
                * 0.5)?)?;

        // 2. x = x + attn(norm_attn(x), pos_embed)
        let xs = (&xs
            + self
                .self_attn
                .forward(&self.norm_self_att.forward(&xs)?, pos_embed)?)?;

        // 3. x = x + conv(norm_conv(x))
        let xs = (&xs + self.conv.forward(&self.norm_conv.forward(&xs)?)?)?;

        // 4. x = x + 0.5 * ff2(norm_ff2(x))
        let xs = (&xs
            + (self
                .feed_forward2
                .forward(&self.norm_feed_forward2.forward(&xs)?)?
                * 0.5)?)?;

        // 5. x = norm_out(x)
        self.norm_out.forward(&xs)
    }
}

// ---------------------------------------------------------------------------
// Subsampling (Conv2d 8x downsampling)
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub struct Subsampling {
    /// Conv layers: [conv2d_0, depthwise_1, pointwise_1, depthwise_2, pointwise_2]
    /// HF weight indices: layers.0, layers.2, layers.3, layers.5, layers.6
    conv_layers: Vec<Conv2d>,
    linear: Linear,
    num_layers: usize,
}

impl Subsampling {
    pub fn load(vb: VarBuilder, cfg: &EncoderConfig) -> Result<Self> {
        let channels = cfg.subsampling_conv_channels;
        let k = cfg.subsampling_conv_kernel_size;
        let stride = cfg.subsampling_conv_stride;
        let padding = (k - 1) / 2;
        let num_layers = (cfg.subsampling_factor as f64).log2() as usize; // 3 for factor=8

        let layers_vb = vb.pp("layers");
        let mut conv_layers = Vec::new();

        // First conv: Conv2d(1 -> channels, k, stride, padding)
        conv_layers.push(conv2d(
            1,
            channels,
            k,
            Conv2dConfig {
                padding,
                stride,
                ..Default::default()
            },
            layers_vb.pp("0"),
        )?);

        // Remaining subsampling layers: depthwise + pointwise pairs
        for i in 0..(num_layers - 1) {
            let base_idx = 2 + i * 3; // layers.2, layers.5
            conv_layers.push(conv2d(
                channels,
                channels,
                k,
                Conv2dConfig {
                    padding,
                    stride,
                    groups: channels,
                    ..Default::default()
                },
                layers_vb.pp(base_idx.to_string()),
            )?);
            conv_layers.push(conv2d(
                channels,
                channels,
                1,
                Conv2dConfig::default(),
                layers_vb.pp((base_idx + 1).to_string()),
            )?);
        }

        let out_length = cfg.num_mel_bins / stride.pow(num_layers as u32);
        let linear = linear(channels * out_length, cfg.hidden_size, vb.pp("linear"))?;

        Ok(Self {
            conv_layers,
            linear,
            num_layers,
        })
    }

    /// Input: (B, T, n_mels) — time-first from feature extractor
    /// Output: (B, T/8, hidden_size)
    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        // (B, T, n_mels) -> (B, 1, T, n_mels) for Conv2d
        let mut h = xs.unsqueeze(1)?;

        // First conv + ReLU
        let mut idx = 0;
        h = self.conv_layers[idx].forward(&h)?.relu()?;
        idx += 1;

        // Remaining: depthwise + pointwise + ReLU
        for _ in 0..(self.num_layers - 1) {
            h = self.conv_layers[idx].forward(&h)?; // depthwise
            idx += 1;
            h = self.conv_layers[idx].forward(&h)?.relu()?; // pointwise + ReLU
            idx += 1;
        }

        // h: (B, C, T/8, mel/8) — both time and mel dims subsampled
        // Reshape to (B, T/8, C * mel/8) for the linear projection
        let (b, _c, t_sub, _mel_sub) = h.dims4()?;
        let h = h.transpose(1, 2)?; // (B, T/8, C, mel/8)
        let h = h.reshape((b, t_sub, ()))?; // (B, T/8, C*mel/8)
        self.linear.forward(&h)
    }
}

// ---------------------------------------------------------------------------
// Encoder (subsampling + positional encoding + N encoder blocks)
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub struct Encoder {
    subsampling: Subsampling,
    encode_positions: RelPositionalEncoding,
    layers: Vec<EncoderBlock>,
    input_scale: f64,
}

impl Encoder {
    pub fn load(vb: VarBuilder, cfg: &EncoderConfig) -> Result<Self> {
        let subsampling = Subsampling::load(vb.pp("subsampling"), cfg)?;
        let encode_positions = RelPositionalEncoding::new(cfg, vb.device())?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(EncoderBlock::load(vb.pp(format!("layers.{i}")), cfg)?);
        }

        Ok(Self {
            subsampling,
            encode_positions,
            layers,
            input_scale: (cfg.hidden_size as f64).sqrt(),
        })
    }

    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let mut h = (self.subsampling.forward(xs)? * self.input_scale)?;

        let seq_len = h.dim(1)?;
        let pos_embed = self
            .encode_positions
            .forward(seq_len, h.dtype(), h.device())?;

        for layer in &self.layers {
            h = layer.forward(&h, &pos_embed)?;
        }

        Ok(h)
    }
}

// ---------------------------------------------------------------------------
// ParakeetForCTC (encoder + CTC head)
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub struct ParakeetForCTC {
    encoder: Encoder,
    ctc_head: Conv1d,
}

impl ParakeetForCTC {
    pub fn load(vb: VarBuilder, cfg: &super::Config) -> Result<Self> {
        let encoder = Encoder::load(vb.pp("encoder"), &cfg.encoder_config)?;
        let ctc_head = conv1d(
            cfg.encoder_config.hidden_size,
            cfg.vocab_size,
            1,
            Conv1dConfig::default(),
            vb.pp("ctc_head"),
        )?;
        Ok(Self { encoder, ctc_head })
    }

    /// Forward pass: input_features (B, T, n_mels) -> logits (B, T', vocab_size)
    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let h = self.encoder.forward(xs)?; // (B, T', hidden_size)
        let h = h.transpose(1, 2)?; // (B, H, T') for Conv1d
        let logits = self.ctc_head.forward(&h)?; // (B, vocab_size, T')
        logits.transpose(1, 2) // (B, T', vocab_size)
    }
}
