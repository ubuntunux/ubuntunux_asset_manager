use core_schema::{AudioTelemetryReport, Diagnostic};
use std::f64::consts::PI;

/// 2nd-order RBJ biquad filter used for 3-band spectral energy estimation and K-weighting.
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    x1: f64,
    x2: f64,
    y1: f64,
    y2: f64,
}

impl Biquad {
    fn lowpass(sr: f64, freq: f64) -> Self {
        let w0 = 2.0 * PI * (freq.min(sr * 0.45) / sr);
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0_f64.sqrt());
        let a0 = 1.0 + alpha;
        Self {
            b0: (1.0 - cos_w0) * 0.5 / a0,
            b1: (1.0 - cos_w0) / a0,
            b2: (1.0 - cos_w0) * 0.5 / a0,
            a1: -2.0 * cos_w0 / a0,
            a2: (1.0 - alpha) / a0,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    fn highpass(sr: f64, freq: f64) -> Self {
        let w0 = 2.0 * PI * (freq.min(sr * 0.45) / sr);
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0_f64.sqrt());
        let a0 = 1.0 + alpha;
        Self {
            b0: (1.0 + cos_w0) * 0.5 / a0,
            b1: -(1.0 + cos_w0) / a0,
            b2: (1.0 + cos_w0) * 0.5 / a0,
            a1: -2.0 * cos_w0 / a0,
            a2: (1.0 - alpha) / a0,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2
            - self.a1 * self.y1
            - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }
}

fn to_db(linear: f64) -> f32 {
    if linear <= 1e-10 {
        -120.0
    } else {
        (20.0 * linear.log10()) as f32
    }
}

fn catmull_rom(y0: f32, y1: f32, y2: f32, y3: f32, t: f32) -> f32 {
    let t2 = t * t;
    let t3 = t2 * t;
    0.5 * ((2.0 * y1)
        + (-y0 + y2) * t
        + (2.0 * y0 - 5.0 * y1 + 4.0 * y2 - y3) * t2
        + (-y0 + 3.0 * y1 - 3.0 * y2 + y3) * t3)
}

/// Computes comprehensive acoustic telemetry over interleaved `f32` PCM samples.
pub fn analyze_pcm(
    samples: &[f32],
    channels: u16,
    sample_rate: u32,
    looping: bool,
    target_label: &str,
) -> AudioTelemetryReport {
    let ch = usize::from(channels.max(1));
    let frames = samples.len() / ch;
    let sr = f64::from(sample_rate.max(1));
    if frames == 0 {
        return AudioTelemetryReport {
            sample_rate,
            channels,
            ..AudioTelemetryReport::default()
        };
    }

    let mut dc_sum = 0.0_f64;
    let mut sq_sum = 0.0_f64;
    let mut k_sq_sum = 0.0_f64;
    let mut true_peak = 0.0_f32;
    let mut low_e = 0.0_f64;
    let mut mid_e = 0.0_f64;
    let mut high_e = 0.0_f64;

    let mut k_hp = Biquad::highpass(sr, 60.0);
    let mut lp250 = Biquad::lowpass(sr, 250.0);
    let mut hp4000 = Biquad::highpass(sr, 4000.0);

    for f in 0..frames {
        let mut mono = 0.0_f64;
        for c in 0..ch {
            let s = samples[f * ch + c];
            dc_sum += f64::from(s);
            sq_sum += f64::from(s) * f64::from(s);
            mono += f64::from(s);
            true_peak = true_peak.max(s.abs());
        }
        mono /= ch as f64;
        let k_s = k_hp.process(mono);
        k_sq_sum += k_s * k_s;

        let lo = lp250.process(mono);
        let hi = hp4000.process(mono);
        let mi = mono - lo - hi;
        low_e += lo * lo;
        mid_e += mi * mi;
        high_e += hi * hi;
    }

    // 4× oversampled Catmull-Rom inter-sample true peak estimate per channel.
    if frames >= 4 {
        for c in 0..ch {
            for f in 1..frames.saturating_sub(2) {
                let y0 = samples[(f - 1) * ch + c];
                let y1 = samples[f * ch + c];
                let y2 = samples[(f + 1) * ch + c];
                let y3 = samples[(f + 2) * ch + c];
                for step in 1..4 {
                    let t = step as f32 * 0.25;
                    true_peak = true_peak.max(catmull_rom(y0, y1, y2, y3, t).abs());
                }
            }
        }
    }

    let total_samples = (frames * ch) as f64;
    let dc_offset = (dc_sum / total_samples) as f32;
    let rms = (sq_sum / total_samples).sqrt();
    let rms_dbfs = to_db(rms);
    let true_peak_dbtp = to_db(f64::from(true_peak));
    let crest_factor_db = (true_peak_dbtp - rms_dbfs).max(0.0);

    // Simplified ITU-R BS.1770 integrated loudness approximation.
    let k_mean_sq = k_sq_sum / frames as f64;
    let integrated_lufs = if k_mean_sq <= 1e-12 {
        -120.0
    } else {
        (-0.691 + 10.0 * k_mean_sq.log10()) as f32
    };

    let band_sum = (low_e + mid_e + high_e).max(1e-12);
    let low_band_ratio = (low_e / band_sum) as f32;
    let mid_band_ratio = (mid_e / band_sum) as f32;
    let high_band_ratio = (high_e / band_sum) as f32;

    let mut seam_err = 0.0_f32;
    for c in 0..ch {
        let first = samples[c];
        let last = samples[(frames - 1) * ch + c];
        seam_err += (first - last).abs();
    }
    let loop_zero_crossing_error = seam_err / ch as f32;

    let mut diagnostics = Vec::new();
    if true_peak_dbtp > -0.1 {
        diagnostics.push(Diagnostic::warning(
            "AUDIO_CLIPPING_RISK",
            target_label,
            format!("true peak {true_peak_dbtp:.2} dBTP exceeds -0.1 dBTP ceiling"),
            "Lower output gain or tighten true_peak_ceiling_dbtp.",
        ));
    }
    if dc_offset.abs() > 0.01 {
        diagnostics.push(Diagnostic::warning(
            "AUDIO_DC_OFFSET",
            target_label,
            format!("DC offset {dc_offset:.4} exceeds 0.01"),
            "High-pass filter or subtract mean DC offset before encoding.",
        ));
    }
    if looping && loop_zero_crossing_error > 0.02 {
        diagnostics.push(Diagnostic::warning(
            "AUDIO_LOOP_CLICK_RISK",
            target_label,
            format!("loop seam discontinuity {loop_zero_crossing_error:.4} > 0.02"),
            "Apply loop crossfade or align start/end near zero crossings.",
        ));
    }

    AudioTelemetryReport {
        sample_rate,
        channels,
        duration_sec: frames as f32 / sample_rate.max(1) as f32,
        integrated_lufs,
        true_peak_dbtp,
        rms_dbfs,
        crest_factor_db,
        dc_offset,
        low_band_ratio,
        mid_band_ratio,
        high_band_ratio,
        loop_zero_crossing_error,
        diagnostics,
    }
}

/// Downsamples interleaved PCM amplitude envelope into `bucket_count` normalized peaks `[0..1]`.
pub fn compute_waveform_peaks(samples: &[f32], channels: u16, bucket_count: usize) -> Vec<f32> {
    let ch = usize::from(channels.max(1));
    let frames = samples.len() / ch;
    if frames == 0 || bucket_count == 0 {
        return Vec::new();
    }
    let buckets = bucket_count.min(frames);
    let mut peaks = Vec::with_capacity(buckets);
    for b in 0..buckets {
        let start = b * frames / buckets;
        let end = ((b + 1) * frames / buckets).max(start + 1).min(frames);
        let mut p = 0.0_f32;
        for f in start..end {
            for c in 0..ch {
                p = p.max(samples[f * ch + c].abs());
            }
        }
        peaks.push(p.clamp(0.0, 1.0));
    }
    peaks
}
