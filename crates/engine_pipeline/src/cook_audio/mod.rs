//! Hybrid Foley + SuperCollider `.scd` NRT audio bank cooker, acoustic telemetry
//! analyzer, loudness normalizer, and Ogg Vorbis encoder (`Phase 1-B`, `ADR-003`).

mod analyze;

pub use analyze::{analyze_pcm, compute_waveform_peaks};

use core_schema::{AudioCookReport, AudioLayerKind, HybridAudioBankSpec};
use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use std::fs::{self, File};
use std::num::{NonZeroU8, NonZeroU32};
use std::path::{Path, PathBuf};
use std::process::Command;
use thiserror::Error;
use vorbis_rs::{VorbisDecoder, VorbisEncoderBuilder};

pub const TARGET_SAMPLE_RATE: u32 = 44_100;
pub const TARGET_CHANNELS: u16 = 2;

#[derive(Debug, Error)]
pub enum AudioCookError {
    #[error("IO error at '{path}': {detail}")]
    Io { path: String, detail: String },
    #[error("audio decode error at '{path}': {detail}")]
    Decode { path: String, detail: String },
    #[error("audio encode error at '{path}': {detail}")]
    Encode { path: String, detail: String },
    #[error("SuperCollider NRT render failed for '{path}': {detail}")]
    SuperColliderFailed { path: String, detail: String },
    #[error("JSON parse error at '{path}': {detail}")]
    Json { path: String, detail: String },
}

/// Interleaved `f32` PCM buffer.
#[derive(Clone, Debug)]
pub struct DecodedPcm {
    pub sample_rate: u32,
    pub channels: u16,
    pub samples: Vec<f32>,
}

impl DecodedPcm {
    pub fn frame_count(&self) -> usize {
        self.samples.len() / usize::from(self.channels.max(1))
    }
}

/// Decodes a `.wav` or `.ogg` file into interleaved `f32` PCM.
pub fn decode_audio_file(path: &Path) -> Result<DecodedPcm, AudioCookError> {
    let ext = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "wav" => decode_wav(path),
        "ogg" => decode_ogg(path),
        other => Err(AudioCookError::Decode {
            path: path.display().to_string(),
            detail: format!("unsupported audio extension '.{other}' (expected .wav or .ogg)"),
        }),
    }
}

fn decode_wav(path: &Path) -> Result<DecodedPcm, AudioCookError> {
    let mut reader = WavReader::open(path).map_err(|err| AudioCookError::Decode {
        path: path.display().to_string(),
        detail: err.to_string(),
    })?;
    let spec = reader.spec();
    let samples: Vec<f32> = match spec.sample_format {
        SampleFormat::Float => reader.samples::<f32>().map(|r| r.unwrap_or(0.0)).collect(),
        SampleFormat::Int => {
            let max_amp = ((1_i64 << (spec.bits_per_sample.saturating_sub(1))) - 1).max(1) as f32;
            reader
                .samples::<i32>()
                .map(|r| r.unwrap_or(0) as f32 / max_amp)
                .collect()
        }
    };
    Ok(DecodedPcm {
        sample_rate: spec.sample_rate,
        channels: spec.channels,
        samples,
    })
}

fn decode_ogg(path: &Path) -> Result<DecodedPcm, AudioCookError> {
    let file = File::open(path).map_err(|err| AudioCookError::Io {
        path: path.display().to_string(),
        detail: err.to_string(),
    })?;
    let mut decoder = VorbisDecoder::new(file).map_err(|err| AudioCookError::Decode {
        path: path.display().to_string(),
        detail: err.to_string(),
    })?;
    let sr = decoder.sampling_frequency().get();
    let ch = usize::from(decoder.channels().get());
    let mut interleaved = Vec::new();
    while let Some(block) = decoder
        .decode_audio_block()
        .map_err(|err| AudioCookError::Decode {
            path: path.display().to_string(),
            detail: err.to_string(),
        })?
    {
        let chans = block.samples();
        let n_frames = chans.first().map(|c| c.len()).unwrap_or(0);
        for f in 0..n_frames {
            for chan in chans.iter().take(ch) {
                interleaved.push(chan[f]);
            }
        }
    }
    Ok(DecodedPcm {
        sample_rate: sr,
        channels: ch as u16,
        samples: interleaved,
    })
}

/// Writes an interleaved `f32` PCM buffer as a 32-bit float WAV file.
pub fn write_wav_f32(pcm: &DecodedPcm, out_wav: &Path) -> Result<(), AudioCookError> {
    if let Some(parent) = out_wav.parent() {
        fs::create_dir_all(parent).map_err(|err| AudioCookError::Io {
            path: parent.display().to_string(),
            detail: err.to_string(),
        })?;
    }
    let spec = WavSpec {
        channels: pcm.channels.max(1),
        sample_rate: pcm.sample_rate.max(1),
        bits_per_sample: 32,
        sample_format: SampleFormat::Float,
    };
    let mut writer = WavWriter::create(out_wav, spec).map_err(|err| AudioCookError::Encode {
        path: out_wav.display().to_string(),
        detail: err.to_string(),
    })?;
    for &s in &pcm.samples {
        writer
            .write_sample(s)
            .map_err(|err| AudioCookError::Encode {
                path: out_wav.display().to_string(),
                detail: err.to_string(),
            })?;
    }
    writer.finalize().map_err(|err| AudioCookError::Encode {
        path: out_wav.display().to_string(),
        detail: err.to_string(),
    })?;
    Ok(())
}

/// Encodes interleaved `f32` PCM into Ogg Vorbis via `vorbis_rs`.
pub fn encode_ogg_vorbis(pcm: &DecodedPcm, out_ogg: &Path) -> Result<(), AudioCookError> {
    if let Some(parent) = out_ogg.parent() {
        fs::create_dir_all(parent).map_err(|err| AudioCookError::Io {
            path: parent.display().to_string(),
            detail: err.to_string(),
        })?;
    }
    let sr = NonZeroU32::new(pcm.sample_rate.max(8_000)).expect("nonzero sr");
    let ch = NonZeroU8::new(pcm.channels.clamp(1, 2) as u8).expect("nonzero ch");
    let mut out_bytes = Vec::new();
    let mut encoder = VorbisEncoderBuilder::new(sr, ch, &mut out_bytes)
        .map_err(|err| AudioCookError::Encode {
            path: out_ogg.display().to_string(),
            detail: err.to_string(),
        })?
        .build()
        .map_err(|err| AudioCookError::Encode {
            path: out_ogg.display().to_string(),
            detail: err.to_string(),
        })?;

    let frames = pcm.frame_count();
    let ch_usize = usize::from(ch.get());
    let chunk_frames = 1024;
    let mut start = 0;
    while start < frames {
        let end = (start + chunk_frames).min(frames);
        let mut planar: Vec<Vec<f32>> = vec![Vec::with_capacity(end - start); ch_usize];
        for f in start..end {
            for (c, plane) in planar.iter_mut().enumerate() {
                plane.push(pcm.samples[f * ch_usize + c]);
            }
        }
        encoder
            .encode_audio_block(&planar)
            .map_err(|err| AudioCookError::Encode {
                path: out_ogg.display().to_string(),
                detail: err.to_string(),
            })?;
        start = end;
    }
    encoder.finish().map_err(|err| AudioCookError::Encode {
        path: out_ogg.display().to_string(),
        detail: err.to_string(),
    })?;
    fs::write(out_ogg, out_bytes).map_err(|err| AudioCookError::Io {
        path: out_ogg.display().to_string(),
        detail: err.to_string(),
    })?;
    Ok(())
}

/// Renders a SuperCollider `.scd` NRT recipe headlessly using `sclang` (`SC_OUT_WAV`).
pub fn render_scd_nrt(scd_path: &Path, out_wav: &Path) -> Result<(), AudioCookError> {
    render_scd_nrt_with_params(scd_path, out_wav, None)
}

/// Renders a SuperCollider `.scd` NRT recipe with optional JSON parameters (`SC_PARAMS_JSON`).
pub fn render_scd_nrt_with_params(
    scd_path: &Path,
    out_wav: &Path,
    params: Option<&serde_json::Value>,
) -> Result<(), AudioCookError> {
    let sclang = if Path::new("/usr/bin/sclang").is_file() {
        PathBuf::from("/usr/bin/sclang")
    } else {
        PathBuf::from("sclang")
    };
    let sc_cfg = std::env::temp_dir().join("ubuntunux_sc_nrt_cfg");
    let _ = fs::create_dir_all(&sc_cfg);
    let mut cmd = Command::new(&sclang);
    cmd.arg(scd_path)
        .env("XDG_CONFIG_HOME", &sc_cfg)
        .env("QT_QPA_PLATFORM", "offscreen")
        .env("SC_OUT_WAV", out_wav);

    let tmp_params_path = if let Some(val) = params {
        let p = std::env::temp_dir().join(format!(
            "ubuntunux_sc_params_{}_{}.json",
            std::process::id(),
            out_wav
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("layer")
        ));
        let bytes = serde_json::to_vec_pretty(val).map_err(|err| AudioCookError::Json {
            path: p.display().to_string(),
            detail: err.to_string(),
        })?;
        fs::write(&p, bytes).map_err(|err| AudioCookError::Io {
            path: p.display().to_string(),
            detail: err.to_string(),
        })?;
        cmd.env("SC_PARAMS_JSON", &p);
        Some(p)
    } else {
        None
    };

    let output = cmd.output().map_err(|err| {
        if let Some(p) = &tmp_params_path {
            let _ = fs::remove_file(p);
        }
        AudioCookError::SuperColliderFailed {
            path: scd_path.display().to_string(),
            detail: format!("failed to spawn sclang: {err}"),
        }
    })?;
    if let Some(p) = tmp_params_path {
        let _ = fs::remove_file(p);
    }
    if !output.status.success() || !out_wav.is_file() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        return Err(AudioCookError::SuperColliderFailed {
            path: scd_path.display().to_string(),
            detail: format!(
                "exit={:?} stdout={} stderr={}",
                output.status.code(),
                stdout.trim(),
                stderr.trim()
            ),
        });
    }
    Ok(())
}

fn resample_to_stereo_44k(pcm: &DecodedPcm) -> DecodedPcm {
    let src_ch = usize::from(pcm.channels.max(1));
    let src_frames = pcm.frame_count();
    if src_frames == 0 {
        return DecodedPcm {
            sample_rate: TARGET_SAMPLE_RATE,
            channels: TARGET_CHANNELS,
            samples: Vec::new(),
        };
    }
    let ratio = f64::from(pcm.sample_rate) / f64::from(TARGET_SAMPLE_RATE);
    let dst_frames = ((src_frames as f64) / ratio).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(dst_frames * 2);
    for i in 0..dst_frames {
        let pos = i as f64 * ratio;
        let idx = (pos.floor() as usize).min(src_frames - 1);
        let next = (idx + 1).min(src_frames - 1);
        let frac = (pos - idx as f64) as f32;
        let sample_ch = |c: usize| -> f32 {
            let sc = c.min(src_ch - 1);
            let s0 = pcm.samples[idx * src_ch + sc];
            let s1 = pcm.samples[next * src_ch + sc];
            s0 + (s1 - s0) * frac
        };
        let l = sample_ch(0);
        let r = if src_ch >= 2 { sample_ch(1) } else { l };
        out.push(l);
        out.push(r);
    }
    DecodedPcm {
        sample_rate: TARGET_SAMPLE_RATE,
        channels: TARGET_CHANNELS,
        samples: out,
    }
}

/// Cooks a [`HybridAudioBankSpec`] JSON file into normalized `<bank_id>.ogg` + `<bank_id>.bank`.
pub fn cook_hybrid_bank_file(
    spec_path: &Path,
    out_dir: &Path,
) -> Result<AudioCookReport, AudioCookError> {
    let raw = fs::read_to_string(spec_path).map_err(|err| AudioCookError::Io {
        path: spec_path.display().to_string(),
        detail: err.to_string(),
    })?;
    let spec: HybridAudioBankSpec =
        serde_json::from_str(&raw).map_err(|err| AudioCookError::Json {
            path: spec_path.display().to_string(),
            detail: err.to_string(),
        })?;
    let base_dir = spec_path.parent().unwrap_or_else(|| Path::new("."));
    cook_hybrid_bank(base_dir, &spec, out_dir)
}

/// Mixes all Foley and SuperCollider NRT layers, normalizes loudness, and emits `.ogg` + `.bank`.
pub fn cook_hybrid_bank(
    base_dir: &Path,
    spec: &HybridAudioBankSpec,
    out_dir: &Path,
) -> Result<AudioCookReport, AudioCookError> {
    fs::create_dir_all(out_dir).map_err(|err| AudioCookError::Io {
        path: out_dir.display().to_string(),
        detail: err.to_string(),
    })?;
    let mut mixed: Vec<f32> = Vec::new();
    for (idx, layer) in spec.layers.iter().enumerate() {
        let src_path = base_dir.join(&layer.source_path);
        let pcm = match layer.kind {
            AudioLayerKind::TransientFoley => decode_audio_file(&src_path)?,
            AudioLayerKind::SuperColliderNrt => {
                let tmp_wav = std::env::temp_dir().join(format!(
                    "ubuntunux_sc_{}_{}_{idx}.wav",
                    spec.bank_id,
                    std::process::id()
                ));
                render_scd_nrt_with_params(&src_path, &tmp_wav, layer.params.as_ref())?;
                let decoded = decode_audio_file(&tmp_wav);
                let _ = fs::remove_file(&tmp_wav);
                decoded?
            }
        };
        let stereo = resample_to_stereo_44k(&pcm);
        let offset_frames =
            ((layer.offset_ms.max(0.0) / 1000.0) * TARGET_SAMPLE_RATE as f32) as usize;
        let needed = (offset_frames + stereo.frame_count()) * 2;
        if mixed.len() < needed {
            mixed.resize(needed, 0.0);
        }
        let gain = 10.0_f32.powf(layer.gain_db / 20.0);
        for (i, s) in stereo.samples.into_iter().enumerate() {
            mixed[offset_frames * 2 + i] += s * gain;
        }
    }

    if !mixed.is_empty() {
        let mean: f64 = mixed.iter().map(|&s| f64::from(s)).sum::<f64>() / mixed.len() as f64;
        for s in &mut mixed {
            *s -= mean as f32;
        }
    }

    let before = analyze_pcm(
        &mixed,
        TARGET_CHANNELS,
        TARGET_SAMPLE_RATE,
        spec.looping,
        &spec.bank_id,
    );
    let mut gain_db = (spec.target_lufs - before.integrated_lufs).clamp(-24.0, 24.0);
    let max_headroom_db = spec.true_peak_ceiling_dbtp - before.true_peak_dbtp;
    if gain_db > max_headroom_db && before.true_peak_dbtp > -90.0 {
        gain_db = max_headroom_db;
    }
    let linear_gain = 10.0_f32.powf(gain_db / 20.0);
    let ceiling_lin = 10.0_f32.powf(spec.true_peak_ceiling_dbtp / 20.0);
    for s in &mut mixed {
        *s = (*s * linear_gain).clamp(-ceiling_lin, ceiling_lin);
    }

    let final_pcm = DecodedPcm {
        sample_rate: TARGET_SAMPLE_RATE,
        channels: TARGET_CHANNELS,
        samples: mixed,
    };
    let after = analyze_pcm(
        &final_pcm.samples,
        TARGET_CHANNELS,
        TARGET_SAMPLE_RATE,
        spec.looping,
        &spec.bank_id,
    );
    let waveform_peaks = compute_waveform_peaks(&final_pcm.samples, TARGET_CHANNELS, 256);

    let ogg_path = out_dir.join(format!("{}.ogg", spec.bank_id));
    let bank_path = out_dir.join(format!("{}.bank", spec.bank_id));
    encode_ogg_vorbis(&final_pcm, &ogg_path)?;

    let report = AudioCookReport {
        bank_id: spec.bank_id.clone(),
        cooked_ogg_path: ogg_path.display().to_string(),
        cooked_bank_path: bank_path.display().to_string(),
        layer_count: spec.layers.len(),
        gain_applied_db: gain_db,
        before,
        after,
        waveform_peaks,
    };
    let bank_json = serde_json::to_vec_pretty(&report).map_err(|err| AudioCookError::Encode {
        path: bank_path.display().to_string(),
        detail: err.to_string(),
    })?;
    fs::write(&bank_path, bank_json).map_err(|err| AudioCookError::Io {
        path: bank_path.display().to_string(),
        detail: err.to_string(),
    })?;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use core_schema::AudioLayerSpec;
    use std::f32::consts::TAU;
    use std::sync::atomic::{AtomicU64, Ordering};

    fn tmp_dir(tag: &str) -> PathBuf {
        static N: AtomicU64 = AtomicU64::new(0);
        let k = N.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!(
            "ubuntunux_cook_aud_{tag}_{}_{k}",
            std::process::id()
        ))
    }

    #[test]
    fn telemetry_detects_loop_click_and_dc_offset_and_normalizes_ogg() {
        let dir = tmp_dir("norm");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let sr = 44_100u32;
        let frames = sr as usize / 2;
        let mut samples = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let t = i as f32 / sr as f32;
            let env = (-t * 6.0).exp();
            let s = (TAU * 220.0 * t).sin() * 0.25 * env;
            samples.push(s);
            samples.push(s);
        }
        let wav_path = dir.join("foley.wav");
        write_wav_f32(
            &DecodedPcm {
                sample_rate: sr,
                channels: 2,
                samples,
            },
            &wav_path,
        )
        .unwrap();

        // Loop click detection check.
        let mut bad = vec![0.0_f32; 200];
        bad[0] = 0.0;
        bad[199] = 0.8;
        let t_bad = analyze_pcm(&bad, 1, 44_100, true, "bad_loop");
        assert!(
            t_bad
                .diagnostics
                .iter()
                .any(|d| d.code == "AUDIO_LOOP_CLICK_RISK")
        );

        let spec = HybridAudioBankSpec {
            bank_id: "test_hit".to_owned(),
            looping: false,
            target_lufs: -14.0,
            true_peak_ceiling_dbtp: -1.0,
            category: Some("sfx".to_owned()),
            layers: vec![AudioLayerSpec {
                kind: AudioLayerKind::TransientFoley,
                source_path: "foley.wav".to_owned(),
                gain_db: 0.0,
                offset_ms: 0.0,
                params: None,
            }],
        };
        let report = cook_hybrid_bank(&dir, &spec, &dir.join("out")).unwrap();
        assert!(Path::new(&report.cooked_ogg_path).is_file());
        assert!(report.after.true_peak_dbtp <= -0.95);
        assert!(!report.waveform_peaks.is_empty());

        let decoded_ogg = decode_audio_file(Path::new(&report.cooked_ogg_path)).unwrap();
        assert!(decoded_ogg.frame_count() > frames / 2);

        let _ = fs::remove_dir_all(&dir);
    }
}
