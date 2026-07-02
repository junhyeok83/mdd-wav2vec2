"""Resample all annotated wav files from 44.1kHz to 16kHz for wav2vec2."""

import os
from pathlib import Path
import soundfile as sf
import numpy as np

try:
    import librosa
    USE_LIBROSA = True
except ImportError:
    import subprocess
    USE_LIBROSA = False

BASE_DIR = Path("/Users/junhuckjung/Desktop/clazy")
SPEAKERS = ["HJK", "HKK", "YDCK", "YKWK"]
TARGET_SR = 16000
OUTPUT_DIR = BASE_DIR / "wav_16k"


def resample_with_librosa(src: str, dst: str):
    y, sr = librosa.load(src, sr=TARGET_SR)
    sf.write(dst, y, TARGET_SR)


def resample_with_sox(src: str, dst: str):
    subprocess.run(
        ["sox", src, "-r", str(TARGET_SR), dst],
        check=True, capture_output=True,
    )


def main():
    # Collect all annotation file stems to know which wavs to resample
    annotated_utts = set()
    for speaker in SPEAKERS:
        ann_dir = BASE_DIR / f"{speaker}_all" / "annotation"
        for f in ann_dir.glob("*.TextGrid"):
            annotated_utts.add(f.stem)

    print(f"Unique annotated utterances: {len(annotated_utts)}")

    resample_fn = resample_with_librosa if USE_LIBROSA else resample_with_sox
    method = "librosa" if USE_LIBROSA else "sox"
    print(f"Using: {method}")

    total = 0
    for speaker in SPEAKERS:
        wav_dir = BASE_DIR / f"{speaker}_all" / "wav"
        out_dir = OUTPUT_DIR / speaker
        out_dir.mkdir(parents=True, exist_ok=True)

        count = 0
        for utt_id in sorted(annotated_utts):
            src = wav_dir / f"{utt_id}.wav"
            dst = out_dir / f"{utt_id}.wav"

            if not src.exists():
                continue
            if dst.exists():
                count += 1
                continue

            resample_fn(str(src), str(dst))
            count += 1

        print(f"[{speaker}] {count} files resampled to {out_dir}")
        total += count

    print(f"\nTotal: {total} files at {TARGET_SR}Hz in {OUTPUT_DIR}")

    # Verify a sample
    sample = list((OUTPUT_DIR / SPEAKERS[0]).glob("*.wav"))[0]
    info = sf.info(str(sample))
    print(f"Verification: {sample.name} → {info.samplerate}Hz, {info.duration:.2f}s")


if __name__ == "__main__":
    main()
