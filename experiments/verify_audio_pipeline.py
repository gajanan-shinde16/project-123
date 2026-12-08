"""Phase 4 smoke verification for switchable microphone capture + AST classification."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.audio import (  # noqa: E402
    ASTAudioClassifier,
    AudioCapture,
    AudioMonitor,
    AudioSourceConfig,
    list_clean_microphones,
    load_audio_file_chunks,
)
from modules.common import get_logger, load_config, setup_logging  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Phase 4 audio capture + AST pipeline.")
    parser.add_argument("--mode", choices=["mic", "file"], default="mic")
    parser.add_argument("--device-index", type=int, default=None)
    parser.add_argument("--audio-file", type=str, default="")
    parser.add_argument("--duration-sec", type=float, default=4.0)
    args = parser.parse_args()

    config = load_config()
    setup_logging(config.resolve_path(config.settings["paths"]["logs_dir"]))
    logger = get_logger("verify_audio_pipeline")

    mics = list_clean_microphones()
    print(f"Available clean microphones ({len(mics)}):")
    for m in mics:
        print(f"  - idx={m['index']}: {m['label']} (default={m['is_default']})")

    if args.mode == "file":
        if not args.audio_file:
            print("Provide --audio-file path in file mode.")
            return 1
        clf = ASTAudioClassifier.from_config(config.settings, config.models)
        chunks = load_audio_file_chunks(args.audio_file)
        for ch in chunks:
            res = clf.classify_chunk(ch, skip_silence_gate=True)
            print(
                f"t={res.timestamp:.1f}s | cat={res.detected_category} | "
                f"raw={res.raw_label} ({res.confidence:.3f}) | {res.inference_ms:.1f}ms"
            )
        return 0

    src_cfg = AudioSourceConfig.from_settings(config.settings["audio"])
    if args.device_index is not None:
        src_cfg = AudioSourceConfig(
            mode="microphone",
            device_index=args.device_index,
            sample_rate=src_cfg.sample_rate,
            channels=src_cfg.channels,
            window_seconds=src_cfg.window_seconds,
            hop_seconds=src_cfg.hop_seconds,
            min_rms_energy=src_cfg.min_rms_energy,
        )

    monitor = AudioMonitor(
        capture=AudioCapture(src_cfg),
        classifier=ASTAudioClassifier.from_config(config.settings, config.models),
    )
    ok = monitor.start()
    try:
        time.sleep(args.duration_sec)
        latest = monitor.get_latest()
        status = monitor.get_status()
        logger.info("Audio monitor smoke ok=%s status=%s", ok, status)
        print("\n=== Phase 4 Live Audio Pipeline Smoke Result ===")
        print(f"Mic opened: {ok} | Status: {status}")
        if latest is not None:
            print(
                f"Latest prediction: category={latest.detected_category}, "
                f"raw={latest.raw_label}, conf={latest.confidence:.3f}, "
                f"rms={latest.rms_energy:.4f}, latency={latest.inference_ms:.1f}ms"
            )
        return 0 if ok else 1
    finally:
        monitor.stop()


if __name__ == "__main__":
    raise SystemExit(main())
