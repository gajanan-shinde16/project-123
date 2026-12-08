"""Unit and integration tests for Phase 4 audio capture, log-Mel spectrogram, and AST classifier."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from modules.audio import (
    ASTAudioClassifier,
    AudioCapture,
    AudioChunk,
    AudioMonitor,
    AudioSourceConfig,
    compute_acoustic_activity,
    compute_log_mel_spectrogram,
    list_clean_microphones,
    load_audio_file_chunks,
)
from modules.audio.audio_capture import resample_audio


def test_list_clean_microphones_filters_loopback() -> None:
    mics = list_clean_microphones(include_loopback=False)
    assert isinstance(mics, list)
    for m in mics:
        low = m["name"].lower()
        assert "pc speaker" not in low
        assert "stereo mix" not in low


def test_resample_audio_and_log_mel_shape() -> None:
    sr_in = 44100
    t = np.linspace(0, 1.0, sr_in, endpoint=False, dtype=np.float32)
    sine = 0.2 * np.sin(2.0 * np.pi * 1000.0 * t).astype(np.float32)

    out = resample_audio(sine, orig_sr=44100, target_sr=16000)
    assert out.dtype == np.float32
    assert abs(len(out) - 16000) <= 5

    mel = compute_log_mel_spectrogram(out, sample_rate=16000, n_mels=128)
    assert mel.shape[0] == 128
    assert mel.shape[1] > 50
    assert np.all(np.isfinite(mel))


def test_load_audio_file_chunks(tmp_path: Path) -> None:
    wav_path = tmp_path / "sample.wav"
    sr = 16000
    t = np.linspace(0, 3.5, int(3.5 * sr), endpoint=False, dtype=np.float32)
    wave = (0.3 * np.sin(2.0 * np.pi * 880.0 * t)).astype(np.float32)
    sf.write(str(wav_path), wave, sr)

    chunks = load_audio_file_chunks(wav_path, target_sr=16000, window_seconds=2.0, hop_seconds=1.0)
    assert len(chunks) == 2
    assert chunks[0].timestamp == 0.0
    assert chunks[1].timestamp == 1.0
    assert chunks[0].rms_energy > 0.1
    assert len(chunks[0].waveform) == 32000


def test_ast_label_mapping_and_silence_gate() -> None:
    clf = ASTAudioClassifier(min_rms_energy=0.01)
    assert clf.map_label_to_category("Screaming") == "screaming"
    assert clf.map_label_to_category("Shout") == "shouting"
    assert clf.map_label_to_category("Shatter") == "glass_breaking"
    assert clf.map_label_to_category("Police car (siren)") == "siren"
    assert clf.map_label_to_category("Smoke detector, smoke alarm") == "alarm"
    assert clf.map_label_to_category("Gunshot, gunfire") == "gunshot"
    assert clf.map_label_to_category("Rain") == "normal_environment"

    quiet = np.zeros(16000, dtype=np.float32)
    res = clf.classify_waveform(quiet, sample_rate=16000, timestamp=5.0)
    assert res.detected_category == "normal_environment"
    assert res.is_alert is False
    assert res.inference_ms == 0.0


def test_audio_capture_invalid_device_fallback() -> None:
    cap = AudioCapture(AudioSourceConfig(device_index=9999, window_seconds=1.0))
    ok = cap.start()
    cap.stop()
    assert isinstance(ok, bool)


def test_acoustic_prefilter_skips_steady_hum_and_passes_transients() -> None:
    sr = 16000
    t = np.linspace(0, 3.0, 3 * sr, endpoint=False, dtype=np.float32)
    steady_hum = (0.019 * np.sin(2.0 * np.pi * 120.0 * t)).astype(np.float32)

    clf = ASTAudioClassifier(
        min_rms_energy=0.010,
        acoustic_prefilter=True,
        prefilter_high_rms=0.030,
        prefilter_min_peak=0.12,
        prefilter_min_crest=5.0,
        prefilter_min_burst=2.2,
        prefilter_min_hf_ratio=0.45,
    )
    should_run_hum, rms_hum, reason_hum = clf.passes_acoustic_prefilter(steady_hum, sample_rate=sr)
    assert rms_hum >= 0.010
    assert should_run_hum is False
    assert "Pre-Filtered" in reason_hum

    # Calling classify_waveform skips heavy model load cleanly on steady hum
    res_hum = clf.classify_waveform(steady_hum, sample_rate=sr, timestamp=1.0)
    assert res_hum.detected_category == "normal_environment"
    assert res_hum.inference_ms == 0.0

    # Sharp glass-like transient inside quiet background triggers AST
    burst = steady_hum.copy()
    burst[20000:21600] += 0.35 * np.sin(2.0 * np.pi * 2400.0 * t[20000:21600])
    stats_burst = compute_acoustic_activity(burst, sample_rate=sr)
    assert stats_burst["burst"] >= 2.2
    should_run_burst, _, _ = clf.passes_acoustic_prefilter(burst, sample_rate=sr)
    assert should_run_burst is True

    monitor = AudioMonitor(capture=AudioCapture(AudioSourceConfig(window_seconds=1.0)), classifier=clf, execution_mode="thread")
    chunk_res = monitor.classify_chunk(AudioChunk(waveform=steady_hum, sample_rate=sr, timestamp=2.0, rms_energy=rms_hum, source_label="test"))
    assert chunk_res.inference_ms == 0.0
    assert monitor._prefilter_skipped_count == 1
