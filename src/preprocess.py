"""
L2-ARCTIC Korean Speaker Data Preprocessing for MDD Pipeline
=============================================================
- Parses annotation TextGrids (150/speaker × 4 speakers = 600 total)
- Extracts phone-level canonical/actual sequences with error labels
- Verifies audio (16kHz for wav2vec2)
- Builds unified manifest and phone vocabulary
- Splits into train/val/test (utterance-level)
"""

import os
import re
import json
import random
from pathlib import Path
from collections import Counter

import tgt
import soundfile as sf
import pandas as pd

# ─── Config ──────────────────────────────────────────────────────────────────
BASE_DIR = Path("/Users/junhuckjung/Desktop/clazy")
SPEAKERS_KOREAN = ["HJK", "HKK", "YDCK", "YKWK"]
SPEAKERS_CHINESE = ["BWC", "LXC", "NCC", "TXHC"]
SPEAKERS_VIETNAMESE = ["HQTV", "PNV", "THV", "TLV"]
SPEAKERS = SPEAKERS_KOREAN + SPEAKERS_CHINESE + SPEAKERS_VIETNAMESE
OUTPUT_DIR = BASE_DIR / "processed"
SEED = 42
SPLIT_RATIO = {"train": 0.7, "val": 0.15, "test": 0.15}
WAV_16K_DIR = BASE_DIR / "wav_16k"  # Resampled 16kHz audio

# Artifact tokens that leak from annotator notes — not real phones
PHONE_ARTIFACTS = {"err", "s", "SIL", "Z_", "L*", "R*", "sil", "sp", ""}

# ─── TextGrid Parsing ───────────────────────────────────────────────────────

def parse_phone_label(text: str) -> dict:
    """Parse a phone-tier text entry from L2-ARCTIC annotation.

    Formats:
      - "F"            → correct phone F
      - "DH,D,s"       → canonical DH, actual D, substitution
      - "DH, D, s"     → same with spaces
      - "sil,D,a"      → silence → actual D, addition
      - "R,sil,d"      → canonical R → silence, deletion
      - "sil" / "sp" / "" → silence/pause markers
    """
    text = text.strip()

    # Silence / pause / empty
    if text in ("", "sil", "sp"):
        return {"canonical": text, "actual": text, "error_type": "silence"}

    # Split by comma
    parts = [p.strip() for p in text.split(",")]

    # Filter out empty parts from trailing commas
    parts = [p for p in parts if p]

    if len(parts) == 1:
        # Correct pronunciation
        return {"canonical": parts[0], "actual": parts[0], "error_type": "correct"}
    elif len(parts) >= 3:
        canonical = parts[0]
        actual = parts[1]
        error_type_raw = parts[2].strip().lower().rstrip(".,;")

        # Normalize error type
        if error_type_raw in ("s", "sm"):
            error_type = "substitution"
        elif error_type_raw == "d":
            error_type = "deletion"
        elif error_type_raw == "a":
            error_type = "addition"
        else:
            error_type = "substitution"  # default for malformed

        return {"canonical": canonical, "actual": actual, "error_type": error_type}
    elif len(parts) == 2:
        # Malformed: e.g., "d,s" — treat as substitution
        return {"canonical": parts[0], "actual": parts[1], "error_type": "substitution"}

    return {"canonical": text, "actual": text, "error_type": "correct"}


def _parse_textgrid_manual(tg_path: str) -> dict:
    """Manual TextGrid parser as fallback when tgt fails (e.g., 3-tier files)."""
    with open(tg_path, "r") as f:
        content = f.read()

    result = {"words": [], "phones": [], "duration": 0}

    # Extract xmax from header
    import re as _re
    m = _re.search(r'^xmax = ([\d.]+)', content, _re.MULTILINE)
    if m:
        result["duration"] = float(m.group(1))

    # Split into tiers by 'item ['
    tier_chunks = _re.split(r'    item \[\d+\]:', content)[1:]

    for chunk in tier_chunks:
        name_m = _re.search(r'name = "(\w+)"', chunk)
        if not name_m:
            continue
        tier_name = name_m.group(1).lower()
        if tier_name not in ("words", "phones"):
            continue

        intervals = _re.findall(
            r'xmin = ([\d.e+-]+)\s*\n\s*xmax = ([\d.e+-]+)\s*\n\s*text = "(.*?)"',
            chunk
        )
        for xmin_s, xmax_s, text in intervals:
            if tier_name == "words":
                if text.strip():
                    result["words"].append({
                        "text": text.strip(),
                        "start": float(xmin_s),
                        "end": float(xmax_s),
                    })
            elif tier_name == "phones":
                label = parse_phone_label(text)
                label["start"] = float(xmin_s)
                label["end"] = float(xmax_s)
                result["phones"].append(label)

    return result


def parse_annotation_textgrid(tg_path: str) -> dict:
    """Parse an annotation TextGrid file and extract word/phone tiers."""
    try:
        tg = tgt.io.read_textgrid(tg_path)
    except Exception:
        return _parse_textgrid_manual(tg_path)
    tier_names = [t.name for t in tg.tiers]

    result = {
        "words": [],
        "phones": [],
        "duration": tg.end_time - tg.start_time,
    }

    # Parse word tier
    word_tier = None
    for t in tg.tiers:
        if t.name.lower() == "words":
            word_tier = t
            break

    if word_tier:
        for interval in word_tier.intervals:
            text = interval.text.strip()
            if text:
                result["words"].append({
                    "text": text,
                    "start": interval.start_time,
                    "end": interval.end_time,
                })

    # Parse phone tier (tier 2 — "phones", NOT "IPA")
    phone_tier = None
    for t in tg.tiers:
        if t.name.lower() == "phones":
            phone_tier = t
            break

    if phone_tier:
        for interval in phone_tier.intervals:
            label = parse_phone_label(interval.text)
            label["start"] = interval.start_time
            label["end"] = interval.end_time
            result["phones"].append(label)

    return result


# ─── Audio Verification ─────────────────────────────────────────────────────

def verify_audio(wav_path: str) -> dict:
    """Check sample rate and duration of a wav file."""
    info = sf.info(wav_path)
    return {
        "sample_rate": info.samplerate,
        "duration": info.duration,
        "channels": info.channels,
        "frames": info.frames,
    }


# ─── Main Pipeline ──────────────────────────────────────────────────────────

def build_manifest():
    """Build the full manifest from all speakers' annotation files."""
    records = []
    phone_vocab = Counter()
    error_stats = Counter()
    sr_issues = []

    for speaker in SPEAKERS:
        speaker_dir = BASE_DIR / f"{speaker}_all"
        annotation_dir = speaker_dir / "annotation"
        wav_dir_orig = speaker_dir / "wav"
        wav_dir_16k = WAV_16K_DIR / speaker
        transcript_dir = speaker_dir / "transcript"

        if not annotation_dir.exists():
            print(f"WARNING: {annotation_dir} not found, skipping")
            continue

        annotation_files = sorted(annotation_dir.glob("*.TextGrid"))
        print(f"[{speaker}] Found {len(annotation_files)} annotated files")

        for tg_file in annotation_files:
            utt_id = tg_file.stem  # e.g., arctic_a0003
            wav_path_16k = wav_dir_16k / f"{utt_id}.wav"
            wav_path_orig = wav_dir_orig / f"{utt_id}.wav"
            transcript_path = transcript_dir / f"{utt_id}.txt"

            # Use 16kHz version if available, else original
            wav_path = wav_path_16k if wav_path_16k.exists() else wav_path_orig
            if not wav_path.exists():
                print(f"  WARNING: {wav_path} not found, skipping")
                continue

            # Parse annotation
            annotation = parse_annotation_textgrid(str(tg_file))

            # Verify audio
            audio_info = verify_audio(str(wav_path))
            if audio_info["sample_rate"] != 16000:
                sr_issues.append((str(wav_path), audio_info["sample_rate"]))

            # Read transcript
            sentence = ""
            if transcript_path.exists():
                sentence = transcript_path.read_text().strip()

            # Extract phone sequences (skip silence markers)
            phones = [p for p in annotation["phones"]
                      if p["error_type"] != "silence"]

            canonical_seq = []
            actual_seq = []
            labels = []

            for p in phones:
                canonical_seq.append(p["canonical"])
                actual_seq.append(p["actual"])
                labels.append(p["error_type"])
                error_stats[p["error_type"]] += 1

                # Build vocab from actual phones (CTC target)
                if p["actual"] not in PHONE_ARTIFACTS:
                    phone_vocab[p["actual"]] += 1
                if p["canonical"] not in PHONE_ARTIFACTS:
                    phone_vocab[p["canonical"]] += 1

            record = {
                "speaker": speaker,
                "utterance_id": utt_id,
                "wav_path": str(wav_path),
                "duration": audio_info["duration"],
                "sample_rate": audio_info["sample_rate"],
                "sentence": sentence,
                "canonical_phones": " ".join(canonical_seq),
                "actual_phones": " ".join(actual_seq),
                "phone_labels": " ".join(labels),
                "n_phones": len(phones),
                "n_errors": sum(1 for l in labels if l != "correct"),
                "words": json.dumps([w["text"] for w in annotation["words"]]),
            }
            records.append(record)

    return records, phone_vocab, error_stats, sr_issues


def split_data(records: list, seed: int = SEED) -> dict:
    """Utterance-level stratified split across all speakers."""
    random.seed(seed)

    # Group by utterance_id (same utterance across speakers)
    utt_ids = sorted(set(r["utterance_id"] for r in records))
    random.shuffle(utt_ids)

    n = len(utt_ids)
    n_train = int(n * SPLIT_RATIO["train"])
    n_val = int(n * SPLIT_RATIO["val"])

    train_ids = set(utt_ids[:n_train])
    val_ids = set(utt_ids[n_train:n_train + n_val])
    test_ids = set(utt_ids[n_train + n_val:])

    splits = {"train": [], "val": [], "test": []}
    for r in records:
        if r["utterance_id"] in train_ids:
            splits["train"].append(r)
        elif r["utterance_id"] in val_ids:
            splits["val"].append(r)
        else:
            splits["test"].append(r)

    return splits


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("L2-ARCTIC MDD Preprocessing Pipeline")
    print("=" * 60)

    # Step 1: Build manifest
    print("\n[1/4] Parsing annotations and verifying audio...")
    records, phone_vocab, error_stats, sr_issues = build_manifest()
    print(f"  Total records: {len(records)}")

    # Step 2: Report audio issues
    print("\n[2/4] Audio verification...")
    if sr_issues:
        print(f"  ⚠ {len(sr_issues)} files NOT 16kHz:")
        for path, sr in sr_issues[:5]:
            print(f"    {path}: {sr}Hz")
        if len(sr_issues) > 5:
            print(f"    ... and {len(sr_issues) - 5} more")
    else:
        print("  All files checked (sample rate will be shown below)")

    # Show actual sample rates
    sr_set = set(r["sample_rate"] for r in records)
    print(f"  Unique sample rates: {sr_set}")

    # Step 3: Phone vocabulary
    print("\n[3/4] Building phone vocabulary...")
    sorted_vocab = sorted(phone_vocab.items(), key=lambda x: -x[1])
    vocab = {phone: idx for idx, (phone, _) in enumerate(sorted_vocab)}
    # Add special tokens
    vocab["<pad>"] = len(vocab)
    vocab["<unk>"] = len(vocab)
    vocab["<blank>"] = len(vocab)  # CTC blank

    print(f"  Vocabulary size: {len(vocab)} phones")
    print(f"  Top 20: {[p for p, _ in sorted_vocab[:20]]}")

    vocab_path = OUTPUT_DIR / "phone_vocab.json"
    with open(vocab_path, "w") as f:
        json.dump(vocab, f, indent=2, ensure_ascii=False)
    print(f"  Saved to {vocab_path}")

    # Step 4: Split and save
    print("\n[4/4] Splitting data (utterance-level)...")
    splits = split_data(records)

    for split_name, split_records in splits.items():
        df = pd.DataFrame(split_records)
        csv_path = OUTPUT_DIR / f"{split_name}.csv"
        df.to_csv(csv_path, index=False)

        n_err = sum(r["n_errors"] for r in split_records)
        n_total = sum(r["n_phones"] for r in split_records)
        err_rate = n_err / n_total * 100 if n_total > 0 else 0

        speakers_in_split = set(r["speaker"] for r in split_records)
        print(f"  {split_name}: {len(split_records)} utterances, "
              f"{n_total} phones, {n_err} errors ({err_rate:.1f}%), "
              f"speakers: {speakers_in_split}")

    # Also save full manifest
    df_all = pd.DataFrame(records)
    df_all.to_csv(OUTPUT_DIR / "manifest_all.csv", index=False)

    # Summary stats
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"  Total utterances: {len(records)}")
    print(f"  Speakers: {SPEAKERS}")
    print(f"  Error distribution:")
    for err_type, count in sorted(error_stats.items(), key=lambda x: -x[1]):
        pct = count / sum(error_stats.values()) * 100
        print(f"    {err_type}: {count} ({pct:.1f}%)")

    # Duration stats
    durations = [r["duration"] for r in records]
    print(f"  Duration: min={min(durations):.2f}s, max={max(durations):.2f}s, "
          f"mean={sum(durations)/len(durations):.2f}s, "
          f"total={sum(durations)/60:.1f}min")

    print(f"\nOutput saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
