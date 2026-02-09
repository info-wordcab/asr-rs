//! Parakeet EOU (End-of-Utterance) streaming model.
//!
//! A 120M-param FastConformer with RNNT decoder (LSTM + joint network).
//! Identical encoder architecture to the CTC model but with:
//! - No bias on attention/feedforward/conv layers (only norms have bias)
//! - LSTM decoder with joint network for transducer decoding
//! - Smaller dimensions: hidden=512, 17 layers, 128 mel bins
//!
//! Reference: nvidia/parakeet_realtime_eou_120m-v1

use candle::{DType, Device, Result, Tensor, D};
use candle_nn::{
    conv1d_no_bias, conv2d, embedding, layer_norm, linear, linear_no_bias, Conv1d, Conv1dConfig,
    Conv2d, Conv2dConfig, Embedding, LayerNorm, Linear, Module, VarBuilder,
};

use super::{Config, EncoderConfig};

// ---------------------------------------------------------------------------
// FeedForward (SiLU activation, no bias)
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub struct FeedForward {
    linear1: Linear,
    linear2: Linear,
}

impl FeedForward {
    pub fn load(vb: VarBuilder, cfg: &EncoderConfig) -> Result<Self> {
        let linear1 = linear_no_bias(cfg.hidden_size, cfg.intermediate_size, vb.pp("linear1"))?;
        let linear2 = linear_no_bias(cfg.intermediate_size, cfg.hidden_size, vb.pp("linear2"))?;
        Ok(Self { linear1, linear2 })
    }
}

impl Module for FeedForward {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        xs.apply(&self.linear1)?.silu()?.apply(&self.linear2)
    }
}

// ---------------------------------------------------------------------------
// ConvolutionModule (no bias on conv layers, BatchNorm)
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub struct ConvolutionModule {
    pub pointwise_conv1: Conv1d,
    pub depthwise_conv: Conv1d,
    pub causal_pad_left: usize,
    pub norm: LayerNorm,
    pub pointwise_conv2: Conv1d,
}

impl ConvolutionModule {
    pub fn load(vb: VarBuilder, cfg: &EncoderConfig) -> Result<Self> {
        let channels = cfg.hidden_size;
        let kernel_size = cfg.conv_kernel_size;

        // NeMo EOU uses CausalConv1D: left_pad = kernel_size - 1, right_pad = 0
        // We use padding=0 on the Conv1d and manually pad the left side in forward()
        let causal_pad_left = kernel_size - 1;

        let pointwise_conv1 = conv1d_no_bias(
            channels,
            2 * channels,
            1,
            Conv1dConfig::default(),
            vb.pp("pointwise_conv1"),
        )?;

        let depthwise_conv = conv1d_no_bias(
            channels,
            channels,
            kernel_size,
            Conv1dConfig {
                padding: 0,
                groups: channels,
                ..Default::default()
            },
            vb.pp("depthwise_conv"),
        )?;

        // NeMo uses conv_norm_type=layer_norm despite naming the weights "batch_norm".
        // Load as LayerNorm from the "norm" prefix (already remapped from "batch_norm").
        let norm = layer_norm(channels, 1e-5, vb.pp("norm"))?;

        let pointwise_conv2 = conv1d_no_bias(
            channels,
            channels,
            1,
            Conv1dConfig::default(),
            vb.pp("pointwise_conv2"),
        )?;

        Ok(Self {
            pointwise_conv1,
            depthwise_conv,
            causal_pad_left,
            norm,
            pointwise_conv2,
        })
    }

    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        // Input: (B, T, C) -> transpose to (B, C, T) for Conv1d
        let xs = xs.transpose(1, 2)?;
        let xs = self.pointwise_conv1.forward(&xs)?;
        let xs = glu(&xs, 1)?;
        // Causal padding: pad left by kernel_size - 1, right by 0
        let xs = xs.pad_with_zeros(2, self.causal_pad_left, 0)?;
        let xs = self.depthwise_conv.forward(&xs)?;
        // LayerNorm expects (*, C) — transpose to (B, T, C), normalize, transpose back
        let xs = xs.transpose(1, 2)?;
        let xs = self.norm.forward(&xs)?;
        let xs = xs.transpose(1, 2)?;
        let xs = xs.silu()?;
        let xs = self.pointwise_conv2.forward(&xs)?;
        xs.transpose(1, 2)
    }
}

pub fn glu(xs: &Tensor, dim: usize) -> Result<Tensor> {
    let chunks = xs.chunk(2, dim)?;
    chunks[0].broadcast_mul(&candle_nn::ops::sigmoid(&chunks[1])?)
}

// ---------------------------------------------------------------------------
// RelPositionalEncoding (reuse from model.rs, identical)
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub struct RelPositionalEncoding {
    pub inv_freq: Tensor,
}

impl RelPositionalEncoding {
    pub fn new(cfg: &EncoderConfig, device: &Device) -> Result<Self> {
        let dim = cfg.hidden_size;
        let inv_freq: Vec<f32> = (0..dim)
            .step_by(2)
            .map(|i| 1.0 / 10000_f32.powf(i as f32 / dim as f32))
            .collect();
        let inv_freq = Tensor::from_vec(inv_freq, (dim / 2,), device)?;
        Ok(Self { inv_freq })
    }

    pub fn forward(&self, seq_len: usize, dtype: DType, device: &Device) -> Result<Tensor> {
        let start = (seq_len as i64) - 1;
        let end = -(seq_len as i64);
        let position_ids =
            Tensor::arange_step(start, end, -1i64, device)?.to_dtype(DType::F32)?;
        let inv_freq = self.inv_freq.to_dtype(DType::F32)?;
        let inv_freq = inv_freq.unsqueeze(1)?;
        let position_ids = position_ids.unsqueeze(0)?;
        let freqs = inv_freq.matmul(&position_ids)?;
        let freqs = freqs.t()?;
        let sin = freqs.sin()?;
        let cos = freqs.cos()?;
        let pos_embed = Tensor::stack(&[&sin, &cos], D::Minus1)?;
        let hidden_size = self.inv_freq.dim(0)? * 2;
        let pos_len = 2 * seq_len - 1;
        let pos_embed = pos_embed.reshape((pos_len, hidden_size))?;
        let pos_embed = pos_embed.unsqueeze(0)?;
        pos_embed.to_dtype(dtype)
    }
}

// ---------------------------------------------------------------------------
// RelativeAttention (no bias on projections)
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub struct RelativeAttention {
    pub q_proj: Linear,
    pub k_proj: Linear,
    pub v_proj: Linear,
    pub o_proj: Linear,
    pub relative_k_proj: Linear,
    pub bias_u: Tensor,
    pub bias_v: Tensor,
    pub num_heads: usize,
    pub head_dim: usize,
    pub scale: f64,
}

impl RelativeAttention {
    pub fn load(vb: VarBuilder, cfg: &EncoderConfig) -> Result<Self> {
        let h = cfg.hidden_size;
        let nh = cfg.num_attention_heads;
        let hd = cfg.head_dim();

        let q_proj = linear_no_bias(h, nh * hd, vb.pp("q_proj"))?;
        let k_proj = linear_no_bias(h, nh * hd, vb.pp("k_proj"))?;
        let v_proj = linear_no_bias(h, nh * hd, vb.pp("v_proj"))?;
        let o_proj = linear_no_bias(nh * hd, h, vb.pp("o_proj"))?;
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

    pub fn forward(
        &self,
        xs: &Tensor,
        pos_embed: &Tensor,
        att_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        self.forward_qkv(xs, xs, pos_embed, att_mask)
    }

    /// Forward with separate Q source and K/V source tensors.
    /// For non-streaming: q_src == kv_src. For streaming: kv_src = cat(cache, chunk).
    pub fn forward_qkv(
        &self,
        q_src: &Tensor,
        kv_src: &Tensor,
        pos_embed: &Tensor,
        att_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (b, t_q, _) = q_src.dims3()?;
        let t_kv = kv_src.dim(1)?;

        let q = self
            .q_proj
            .forward(q_src)?
            .reshape((b, t_q, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let k = self
            .k_proj
            .forward(kv_src)?
            .reshape((b, t_kv, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;
        let v = self
            .v_proj
            .forward(kv_src)?
            .reshape((b, t_kv, self.num_heads, self.head_dim))?
            .transpose(1, 2)?;

        let bias_u = self.bias_u.reshape((1, self.num_heads, 1, self.head_dim))?;
        let bias_v = self.bias_v.reshape((1, self.num_heads, 1, self.head_dim))?;

        let q_with_bias_u = q.broadcast_add(&bias_u)?;
        let matrix_ac = q_with_bias_u.matmul(&k.t()?)?;

        let q_with_bias_v = q.broadcast_add(&bias_v)?;
        let rel_k = self.relative_k_proj.forward(pos_embed)?;
        let pos_len = rel_k.dim(1)?;
        let rel_k = rel_k
            .reshape((b, pos_len, self.num_heads, self.head_dim))?
            .permute((0, 2, 3, 1))?;

        let matrix_bd = q_with_bias_v.matmul(&rel_k)?;
        let matrix_bd = Self::rel_shift_streaming(&matrix_bd, t_kv)?;

        let mut attn_scores = ((matrix_ac + matrix_bd)? * self.scale)?;

        // Apply attention mask if provided (banded mask for limited context)
        if let Some(mask) = att_mask {
            let mask = mask.unsqueeze(1)?.broadcast_as(attn_scores.shape())?;
            let neg_inf = Tensor::new(f32::NEG_INFINITY, attn_scores.device())?
                .broadcast_as(attn_scores.shape())?;
            attn_scores = mask.where_cond(&neg_inf, &attn_scores)?;
        }

        let attn_weights = candle_nn::ops::softmax_last_dim(&attn_scores)?;
        let attn_output = attn_weights.matmul(&v)?;

        let attn_output = attn_output
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, t_q, ()))?;
        self.o_proj.forward(&attn_output)
    }

    /// Generalized rel_shift that works for both symmetric (t_q == t_kv) and
    /// asymmetric (streaming) cases. Narrows to t_kv columns.
    pub fn rel_shift_streaming(xs: &Tensor, t_kv: usize) -> Result<Tensor> {
        let (b, nh, t_q, p) = xs.dims4()?;
        let xs = xs.pad_with_zeros(D::Minus1, 1, 0)?;
        let xs = xs.reshape((b, nh, p + 1, t_q))?;
        let xs = xs.narrow(2, 1, p)?;
        let xs = xs.reshape((b, nh, t_q, p))?;
        // In non-streaming: p = 2*t-1, narrow to t. In streaming: p = 2*t_kv-1, narrow to t_kv.
        xs.narrow(D::Minus1, 0, t_kv)
    }

    pub fn rel_shift(xs: &Tensor) -> Result<Tensor> {
        let (b, nh, t, p) = xs.dims4()?;
        let xs = xs.pad_with_zeros(D::Minus1, 1, 0)?;
        let xs = xs.reshape((b, nh, p + 1, t))?;
        let xs = xs.narrow(2, 1, p)?;
        xs.reshape((b, nh, t, p))
    }
}

// ---------------------------------------------------------------------------
// EncoderBlock (Macaron-style Conformer, identical structure)
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub struct EncoderBlock {
    pub feed_forward1: FeedForward,
    pub self_attn: RelativeAttention,
    pub conv: ConvolutionModule,
    pub feed_forward2: FeedForward,
    pub norm_feed_forward1: LayerNorm,
    pub norm_self_att: LayerNorm,
    pub norm_conv: LayerNorm,
    pub norm_feed_forward2: LayerNorm,
    pub norm_out: LayerNorm,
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

    pub fn forward(
        &self,
        xs: &Tensor,
        pos_embed: &Tensor,
        att_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        let xs = (xs
            + (self
                .feed_forward1
                .forward(&self.norm_feed_forward1.forward(xs)?)?
                * 0.5)?)?;

        let xs = (&xs
            + self.self_attn.forward(
                &self.norm_self_att.forward(&xs)?,
                pos_embed,
                att_mask,
            )?)?;

        let xs = (&xs + self.conv.forward(&self.norm_conv.forward(&xs)?)?)?;

        let xs = (&xs
            + (self
                .feed_forward2
                .forward(&self.norm_feed_forward2.forward(&xs)?)?
                * 0.5)?)?;

        self.norm_out.forward(&xs)
    }
}

// ---------------------------------------------------------------------------
// Subsampling (Conv2d 8x downsampling)
// Subsampling layers have bias (unlike encoder layers)
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub struct Subsampling {
    pub conv_layers: Vec<Conv2d>,
    pub lin: Linear,
    pub num_layers: usize,
}

impl Subsampling {
    pub fn load(vb: VarBuilder, cfg: &EncoderConfig) -> Result<Self> {
        let channels = cfg.subsampling_conv_channels;
        let k = cfg.subsampling_conv_kernel_size;
        let stride = cfg.subsampling_conv_stride;
        let num_layers = (cfg.subsampling_factor as f64).log2() as usize;

        let layers_vb = vb.pp("layers");
        let mut conv_layers = Vec::new();

        // NeMo causal subsampling: asymmetric padding applied manually before conv.
        // padding = (left=kernel-1, right=stride-1) on both H and W dims.
        // Conv layers use padding=0 since we pad manually.
        conv_layers.push(conv2d(
            1,
            channels,
            k,
            Conv2dConfig {
                padding: 0,
                stride,
                ..Default::default()
            },
            layers_vb.pp("0"),
        )?);

        for i in 0..(num_layers - 1) {
            let base_idx = 2 + i * 3;
            conv_layers.push(conv2d(
                channels,
                channels,
                k,
                Conv2dConfig {
                    padding: 0,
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

        // Infer linear input size from the weight shape rather than computing it,
        // because NeMo's causal subsampling produces a different output size than
        // standard padding (e.g., 17 instead of 16 for 128 mels).
        let lin_vb = vb.pp("linear");
        let lin_weight = lin_vb.get_unchecked("weight")?;
        let lin_bias = lin_vb.get_unchecked("bias")?;
        let lin = Linear::new(lin_weight, Some(lin_bias));

        Ok(Self {
            conv_layers,
            lin,
            num_layers,
        })
    }

    /// Apply causal padding: (left=kernel-1, right=stride-1) on both H and W dims.
    /// For kernel=3, stride=2: pad H=(2,1), W=(2,1)
    pub fn causal_pad(xs: &Tensor, kernel: usize, stride: usize) -> Result<Tensor> {
        let left = kernel - 1;
        let right = stride - 1;
        // pad_with_zeros args: (dim, left_pad, right_pad)
        // Tensor dims: (B, C, H, W), H=time, W=mel
        let xs = xs.pad_with_zeros(2, left, right)?; // pad H (time)
        xs.pad_with_zeros(3, left, right) // pad W (mel)
    }

    pub fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let mut h = xs.unsqueeze(1)?; // (B, 1, T, n_mels)

        let mut idx = 0;
        // First conv (strided): apply causal padding
        h = Self::causal_pad(&h, 3, 2)?;
        h = self.conv_layers[idx].forward(&h)?.relu()?;
        idx += 1;

        for _ in 0..(self.num_layers - 1) {
            // Depthwise (strided): apply causal padding
            h = Self::causal_pad(&h, 3, 2)?;
            h = self.conv_layers[idx].forward(&h)?;
            idx += 1;
            // Pointwise (no stride): no extra padding needed
            h = self.conv_layers[idx].forward(&h)?.relu()?;
            idx += 1;
        }

        let (b, _c, t_sub, _mel_sub) = h.dims4()?;
        let h = h.transpose(1, 2)?; // (B, T/8, C, mel_sub)
        let h = h.reshape((b, t_sub, ()))?; // (B, T/8, C*mel_sub)
        self.lin.forward(&h)
    }
}

// ---------------------------------------------------------------------------
// Encoder (subsampling + positional encoding + N encoder blocks)
// ---------------------------------------------------------------------------

#[derive(Debug)]
struct Encoder {
    subsampling: Subsampling,
    encode_positions: RelPositionalEncoding,
    layers: Vec<EncoderBlock>,
    att_context_size: [i64; 2],
}

impl Encoder {
    fn load(vb: VarBuilder, cfg: &EncoderConfig) -> Result<Self> {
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
            att_context_size: cfg.att_context_size,
        })
    }

    /// Create banded attention mask for limited context attention.
    /// Returns a (1, T, T) boolean tensor where True = masked (do not attend).
    fn create_att_mask(&self, seq_len: usize, device: &Device) -> Result<Option<Tensor>> {
        let [left, right] = self.att_context_size;
        if left < 0 && right < 0 {
            return Ok(None);
        }

        // Build mask: att_mask[i][j] = True if j is OUTSIDE the window [i-left, i+right]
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

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        // NeMo EOU model has xscale=None — no sqrt(d_model) scaling after subsampling
        let mut h = self.subsampling.forward(xs)?;

        let seq_len = h.dim(1)?;
        let pos_embed = self
            .encode_positions
            .forward(seq_len, h.dtype(), h.device())?;

        let att_mask = self.create_att_mask(seq_len, h.device())?;

        for layer in &self.layers {
            h = layer.forward(&h, &pos_embed, att_mask.as_ref())?;
        }

        Ok(h)
    }
}

// ---------------------------------------------------------------------------
// LSTM Decoder + Joint Network (RNNT)
// ---------------------------------------------------------------------------

/// Single LSTM layer weights.
/// PyTorch LSTM stores: weight_ih_lN [4*hidden, input], weight_hh_lN [4*hidden, hidden]
/// Gate order: input(i), forget(f), cell(g), output(o)
#[derive(Debug)]
pub struct LstmLayer {
    pub weight_ih: Tensor,
    pub weight_hh: Tensor,
    pub bias_ih: Tensor,
    pub bias_hh: Tensor,
    pub hidden_size: usize,
}

impl LstmLayer {
    pub fn forward_step(
        &self,
        x: &Tensor,
        h: &Tensor,
        c: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let gates = x
            .matmul(&self.weight_ih.t()?)?
            .broadcast_add(&self.bias_ih)?
            .broadcast_add(&h.matmul(&self.weight_hh.t()?)?)?
            .broadcast_add(&self.bias_hh)?;

        let hs = self.hidden_size;
        let i_gate = candle_nn::ops::sigmoid(&gates.narrow(1, 0, hs)?)?;
        let f_gate = candle_nn::ops::sigmoid(&gates.narrow(1, hs, hs)?)?;
        let g_gate = gates.narrow(1, 2 * hs, hs)?.tanh()?;
        let o_gate = candle_nn::ops::sigmoid(&gates.narrow(1, 3 * hs, hs)?)?;

        let c_new = (f_gate.mul(c)? + i_gate.mul(&g_gate)?)?;
        let h_new = o_gate.mul(&c_new.tanh()?)?;

        Ok((h_new, c_new))
    }
}

/// Multi-layer LSTM. Supports 1 or more layers.
/// State tensors h/c are (num_layers, batch, hidden) stacked, or for single-layer
/// they can be (batch, hidden) for backward compatibility.
#[derive(Debug)]
pub struct Lstm {
    pub layers: Vec<LstmLayer>,
    pub hidden_size: usize,
    pub num_layers: usize,
}

impl Lstm {
    pub fn load(vb: VarBuilder, input_size: usize, hidden_size: usize) -> Result<Self> {
        Self::load_n_layers(vb, input_size, hidden_size, 1)
    }

    pub fn load_n_layers(
        vb: VarBuilder,
        input_size: usize,
        hidden_size: usize,
        num_layers: usize,
    ) -> Result<Self> {
        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let in_size = if i == 0 { input_size } else { hidden_size };
            layers.push(LstmLayer {
                weight_ih: vb.get((4 * hidden_size, in_size), &format!("weight_ih_l{i}"))?,
                weight_hh: vb.get((4 * hidden_size, hidden_size), &format!("weight_hh_l{i}"))?,
                bias_ih: vb.get(4 * hidden_size, &format!("bias_ih_l{i}"))?,
                bias_hh: vb.get(4 * hidden_size, &format!("bias_hh_l{i}"))?,
                hidden_size,
            });
        }
        Ok(Self {
            layers,
            hidden_size,
            num_layers,
        })
    }

    /// Forward pass for a single time step through all layers.
    /// h, c: each (num_layers, batch, hidden) or (batch, hidden) for single layer.
    /// Returns: (h_new, c_new) same shape as input, plus the final layer's h output.
    pub fn forward_step(
        &self,
        x: &Tensor,
        h: &Tensor,
        c: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        if self.num_layers == 1 {
            // Backward-compatible single-layer path: h/c are (batch, hidden)
            return self.layers[0].forward_step(x, h, c);
        }

        // Multi-layer: h/c are (num_layers, batch, hidden)
        let mut new_h_layers = Vec::with_capacity(self.num_layers);
        let mut new_c_layers = Vec::with_capacity(self.num_layers);
        let mut layer_input = x.clone();

        for (i, lstm_layer) in self.layers.iter().enumerate() {
            let h_i = h.get(i)?; // (batch, hidden)
            let c_i = c.get(i)?;
            let (h_new, c_new) = lstm_layer.forward_step(&layer_input, &h_i, &c_i)?;
            layer_input = h_new.clone();
            new_h_layers.push(h_new);
            new_c_layers.push(c_new);
        }

        let h_out = Tensor::stack(&new_h_layers.iter().collect::<Vec<_>>(), 0)?;
        let c_out = Tensor::stack(&new_c_layers.iter().collect::<Vec<_>>(), 0)?;
        Ok((h_out, c_out))
    }

    /// Get the output of the last layer's hidden state from stacked h.
    pub fn last_layer_h<'a>(&self, h: &'a Tensor) -> Result<Tensor> {
        if self.num_layers == 1 {
            Ok(h.clone())
        } else {
            h.get(self.num_layers - 1)
        }
    }
}

/// RNNT Decoder: embedding + LSTM + joint network
#[derive(Debug)]
pub struct RnntDecoder {
    pub embedding: Embedding,
    pub lstm: Lstm,
    pub joint_enc: Linear,
    pub joint_pred: Linear,
    pub joint_out: Linear,
    pub blank_id: u32,
    pub dec_hidden: usize,
}

impl RnntDecoder {
    pub fn load(vb: VarBuilder, cfg: &Config) -> Result<Self> {
        let enc_hidden = cfg.encoder_config.hidden_size;
        let dec_hidden = cfg.decoder_hidden_size;
        let joint_hidden = cfg.joint_hidden_size;
        // Embedding has vocab_size + 1 entries (extra for blank)
        let embed_size = cfg.vocab_size + 1;

        let embedding = embedding(embed_size, dec_hidden, vb.pp("embedding"))?;
        let lstm = Lstm::load_n_layers(
            vb.pp("lstm"),
            dec_hidden,
            dec_hidden,
            cfg.decoder_rnn_layers,
        )?;
        let joint_enc = linear(enc_hidden, joint_hidden, vb.pp("joint_enc"))?;
        let joint_pred = linear(dec_hidden, joint_hidden, vb.pp("joint_pred"))?;
        let joint_out = linear(joint_hidden, embed_size, vb.pp("joint_out"))?;

        Ok(Self {
            embedding,
            lstm,
            joint_enc,
            joint_pred,
            joint_out,
            blank_id: cfg.pad_token_id,
            dec_hidden,
        })
    }

    /// Run one decoder step.
    /// encoder_frame: [1, enc_hidden] — single encoder output frame
    /// last_token: u32 — previous token ID
    /// h, c: [1, dec_hidden] — LSTM state
    /// Returns: (logits [vocab+1], new_h, new_c)
    pub fn forward_step(
        &self,
        encoder_frame: &Tensor,
        last_token: u32,
        h: &Tensor,
        c: &Tensor,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        // NeMo bypasses embedding and uses zeros when token is blank (SOS)
        let embed = if last_token == self.blank_id {
            Tensor::zeros((1, self.dec_hidden), DType::F32, encoder_frame.device())?
        } else {
            let token_tensor =
                Tensor::from_vec(vec![last_token], (1,), encoder_frame.device())?;
            self.embedding.forward(&token_tensor)? // [1, dec_hidden]
        };

        // LSTM step (single or multi-layer)
        let (h_new, c_new) = self.lstm.forward_step(&embed, h, c)?;

        // Joint network: project encoder and decoder separately, then combine
        // For multi-layer LSTM, use the last layer's hidden state
        let last_h = self.lstm.last_layer_h(&h_new)?;
        let enc_proj = self.joint_enc.forward(encoder_frame)?; // [1, joint_hidden]
        let dec_proj = self.joint_pred.forward(&last_h)?; // [1, joint_hidden]
        let joint = (enc_proj + dec_proj)?.relu()?;
        let logits = self.joint_out.forward(&joint)?; // [1, vocab+1]
        let logits = logits.squeeze(0)?; // [vocab+1]

        Ok((logits, h_new, c_new))
    }
}

// ---------------------------------------------------------------------------
// EouModel (encoder + RNNT decoder)
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub struct EouModel {
    encoder: Encoder,
    decoder: RnntDecoder,
}

impl EouModel {
    pub fn load(vb: VarBuilder, cfg: &Config) -> Result<Self> {
        let encoder = Encoder::load(vb.pp("encoder"), &cfg.encoder_config)?;
        let decoder = RnntDecoder::load(vb.pp("decoder"), cfg)?;
        Ok(Self { encoder, decoder })
    }

    /// Encode input features.
    /// Input: (B, T, n_mels)
    /// Output: (B, T', hidden_size)
    pub fn encode(&self, features: &Tensor) -> Result<Tensor> {
        self.encoder.forward(features)
    }

    /// Run one decoder step.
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
}
