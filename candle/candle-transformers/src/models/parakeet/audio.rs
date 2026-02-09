/// Parakeet audio preprocessing: WAV PCM -> log-mel spectrogram features.
/// Ported from parakeet-rs/src/audio.rs, using plain Vecs instead of ndarray.
use std::f32::consts::PI;

const LOG_ZERO_GUARD: f32 = 5.960_464_5e-8; // 2^-24
const NORM_EPSILON: f32 = 1e-5;

pub fn apply_preemphasis(audio: &[f32], coef: f32) -> Vec<f32> {
    let mut result = Vec::with_capacity(audio.len());
    result.push(audio[0]);
    for i in 1..audio.len() {
        result.push(audio[i] - coef * audio[i - 1]);
    }
    result
}

fn hann_window(length: usize) -> Vec<f32> {
    (0..length)
        .map(|i| 0.5 - 0.5 * ((2.0 * PI * i as f32) / (length as f32 - 1.0)).cos())
        .collect()
}

/// Compute power spectrogram via STFT using rustfft.
/// Returns shape (freq_bins, num_frames) in row-major order.
#[cfg(feature = "parakeet")]
pub fn stft_power(
    audio: &[f32],
    n_fft: usize,
    hop_length: usize,
    win_length: usize,
) -> Vec<f32> {
    use rustfft::{num_complex::Complex, FftPlanner};

    let pad_amount = n_fft / 2;
    let mut padded = vec![0.0f32; pad_amount];
    padded.extend_from_slice(audio);
    padded.resize(padded.len() + pad_amount, 0.0);

    let window = hann_window(win_length);
    let num_frames = (padded.len() - n_fft) / hop_length + 1;
    let freq_bins = n_fft / 2 + 1;
    let mut spectrogram = vec![0.0f32; freq_bins * num_frames];

    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(n_fft);

    for frame_idx in 0..num_frames {
        let start = frame_idx * hop_length;
        let mut frame: Vec<Complex<f32>> = vec![Complex::new(0.0, 0.0); n_fft];
        for i in 0..win_length.min(padded.len() - start) {
            frame[i] = Complex::new(padded[start + i] * window[i], 0.0);
        }

        fft.process(&mut frame);

        for k in 0..freq_bins {
            let mag = frame[k].norm();
            spectrogram[k * num_frames + frame_idx] = mag * mag;
        }
    }

    spectrogram
}

// Slaney mel scale (matching librosa)
const F_SP: f64 = 200.0 / 3.0;
const MIN_LOG_HZ: f64 = 1000.0;
const MIN_LOG_MEL: f64 = MIN_LOG_HZ / F_SP;
const LOG_STEP: f64 = 0.068_751_777_420_949_12;

fn hz_to_mel_slaney(hz: f64) -> f64 {
    if hz < MIN_LOG_HZ {
        hz / F_SP
    } else {
        MIN_LOG_MEL + (hz / MIN_LOG_HZ).ln() / LOG_STEP
    }
}

fn mel_to_hz_slaney(mel: f64) -> f64 {
    if mel < MIN_LOG_MEL {
        mel * F_SP
    } else {
        MIN_LOG_HZ * ((mel - MIN_LOG_MEL) * LOG_STEP).exp()
    }
}

/// Create Slaney-normalized mel filterbank.
/// Returns shape (n_mels, freq_bins) in row-major order.
pub fn create_mel_filterbank(n_fft: usize, n_mels: usize, sample_rate: usize) -> Vec<f32> {
    let freq_bins = n_fft / 2 + 1;
    let mut filterbank = vec![0.0f32; n_mels * freq_bins];

    let fmax = sample_rate as f64 / 2.0;
    let mel_min = hz_to_mel_slaney(0.0);
    let mel_max = hz_to_mel_slaney(fmax);

    let mel_points: Vec<f64> = (0..=n_mels + 1)
        .map(|i| {
            mel_to_hz_slaney(mel_min + (mel_max - mel_min) * i as f64 / (n_mels + 1) as f64)
        })
        .collect();

    let fft_freqs: Vec<f64> = (0..freq_bins)
        .map(|i| i as f64 * sample_rate as f64 / n_fft as f64)
        .collect();

    let fdiff: Vec<f64> = mel_points.windows(2).map(|w| w[1] - w[0]).collect();

    for i in 0..n_mels {
        for (k, &freq) in fft_freqs.iter().enumerate() {
            let lower = (freq - mel_points[i]) / fdiff[i];
            let upper = (mel_points[i + 2] - freq) / fdiff[i + 1];
            filterbank[i * freq_bins + k] = 0.0f64.max(lower.min(upper)) as f32;
        }
        // Slaney normalization
        let enorm = 2.0 / (mel_points[i + 2] - mel_points[i]);
        for k in 0..freq_bins {
            filterbank[i * freq_bins + k] *= enorm as f32;
        }
    }

    filterbank
}

/// Extract log-mel spectrogram features from raw PCM audio (CTC model).
///
/// Returns features in shape (T, n_mels) row-major — time-first, suitable
/// for direct use as model input after wrapping in a candle Tensor.
///
/// Pipeline: preemphasis -> STFT -> mel filterbank -> log -> per-feature normalize
#[cfg(feature = "parakeet")]
pub fn extract_features(
    pcm: &[f32],
    n_fft: usize,
    hop_length: usize,
    win_length: usize,
    n_mels: usize,
    sample_rate: usize,
    preemphasis_coef: f32,
) -> Vec<f32> {
    let audio = apply_preemphasis(pcm, preemphasis_coef);

    // Power spectrogram: (freq_bins, num_frames) row-major
    let spec = stft_power(&audio, n_fft, hop_length, win_length);
    let freq_bins = n_fft / 2 + 1;
    let num_frames = spec.len() / freq_bins;

    // Mel filterbank: (n_mels, freq_bins) @ (freq_bins, num_frames) -> (n_mels, num_frames)
    let mel_fb = create_mel_filterbank(n_fft, n_mels, sample_rate);
    let mut mel_spec = vec![0.0f32; n_mels * num_frames];
    for m in 0..n_mels {
        for t in 0..num_frames {
            let mut sum = 0.0f32;
            for f in 0..freq_bins {
                sum += mel_fb[m * freq_bins + f] * spec[f * num_frames + t];
            }
            mel_spec[m * num_frames + t] = (sum + LOG_ZERO_GUARD).ln();
        }
    }

    // Transpose to (num_frames, n_mels) — time-first
    let mut features = vec![0.0f32; num_frames * n_mels];
    for t in 0..num_frames {
        for m in 0..n_mels {
            features[t * n_mels + m] = mel_spec[m * num_frames + t];
        }
    }

    // Per-feature normalize: mean=0, std=1 with Bessel's correction (N-1)
    for feat_idx in 0..n_mels {
        let mut sum = 0.0f32;
        for t in 0..num_frames {
            sum += features[t * n_mels + feat_idx];
        }
        let mean = sum / num_frames as f32;

        let mut var_sum = 0.0f32;
        for t in 0..num_frames {
            let diff = features[t * n_mels + feat_idx] - mean;
            var_sum += diff * diff;
        }
        let std = (var_sum / (num_frames as f32 - 1.0)).sqrt() + NORM_EPSILON;

        for t in 0..num_frames {
            features[t * n_mels + feat_idx] = (features[t * n_mels + feat_idx] - mean) / std;
        }
    }

    features
}

// ---------------------------------------------------------------------------
// EOU model: 128-mel, HTK scale, fmax=8000, no per-feature normalization
// ---------------------------------------------------------------------------

fn hz_to_mel_htk(hz: f64) -> f64 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

fn mel_to_hz_htk(mel: f64) -> f64 {
    700.0 * (10.0_f64.powf(mel / 2595.0) - 1.0)
}

/// Create HTK-style mel filterbank with Slaney normalization.
/// Returns shape (n_mels, freq_bins) in row-major order.
pub fn create_mel_filterbank_htk(
    n_fft: usize,
    n_mels: usize,
    sample_rate: usize,
    fmax: f64,
) -> Vec<f32> {
    let freq_bins = n_fft / 2 + 1;
    let mut filterbank = vec![0.0f32; n_mels * freq_bins];

    let mel_min = hz_to_mel_htk(0.0);
    let mel_max = hz_to_mel_htk(fmax);

    let mel_points: Vec<f64> = (0..=n_mels + 1)
        .map(|i| {
            mel_to_hz_htk(mel_min + (mel_max - mel_min) * i as f64 / (n_mels + 1) as f64)
        })
        .collect();

    let fft_freqs: Vec<f64> = (0..freq_bins)
        .map(|i| i as f64 * sample_rate as f64 / n_fft as f64)
        .collect();

    for i in 0..n_mels {
        let left = mel_points[i];
        let center = mel_points[i + 1];
        let right = mel_points[i + 2];
        for (k, &freq) in fft_freqs.iter().enumerate() {
            if freq >= left && freq <= center {
                filterbank[i * freq_bins + k] = ((freq - left) / (center - left)) as f32;
            } else if freq > center && freq <= right {
                filterbank[i * freq_bins + k] = ((right - freq) / (right - center)) as f32;
            }
        }
        // Slaney normalization
        let enorm = 2.0 / (mel_points[i + 2] - mel_points[i]);
        for k in 0..freq_bins {
            filterbank[i * freq_bins + k] *= enorm as f32;
        }
    }

    filterbank
}

/// Extract log-mel features for the EOU model (128 mel bins, no normalization).
///
/// Returns features in shape (T, n_mels) row-major — time-first.
///
/// Pipeline: preemphasis -> STFT -> mel filterbank (Slaney, fmax=sr/2) -> log (no normalization)
/// NeMo uses Slaney mel scale (not HTK) with norm="slaney".
#[cfg(feature = "parakeet")]
pub fn extract_features_eou(
    pcm: &[f32],
    n_fft: usize,
    hop_length: usize,
    win_length: usize,
    n_mels: usize,
    sample_rate: usize,
    preemphasis_coef: f32,
    _fmax: f64,
) -> Vec<f32> {
    let audio = apply_preemphasis(pcm, preemphasis_coef);

    let spec = stft_power(&audio, n_fft, hop_length, win_length);
    let freq_bins = n_fft / 2 + 1;
    let num_frames = spec.len() / freq_bins;

    // Use Slaney mel filterbank (same as CTC model), fmax = sr/2 = 8000
    let mel_fb = create_mel_filterbank(n_fft, n_mels, sample_rate);
    let mut mel_spec = vec![0.0f32; n_mels * num_frames];
    for m in 0..n_mels {
        for t in 0..num_frames {
            let mut sum = 0.0f32;
            for f in 0..freq_bins {
                sum += mel_fb[m * freq_bins + f] * spec[f * num_frames + t];
            }
            mel_spec[m * num_frames + t] = (sum + LOG_ZERO_GUARD).ln();
        }
    }

    // Transpose to (num_frames, n_mels) — time-first
    let mut features = vec![0.0f32; num_frames * n_mels];
    for t in 0..num_frames {
        for m in 0..n_mels {
            features[t * n_mels + m] = mel_spec[m * num_frames + t];
        }
    }

    // No per-feature normalization for EOU model (NeMo normalize="NA")
    features
}
