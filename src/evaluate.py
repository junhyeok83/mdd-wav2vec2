"""
Evaluate 3 MDD models — PER + alignment-based MDD metrics (v2)
================================================================
- PER: edit distance between predicted and actual phone sequences
- MDD: align predicted vs canonical using DP, then classify each position
Usage: modal run evaluate.py
"""

import json
import modal

app = modal.App("crazycloud-mdd-eval")

data_vol = modal.Volume.from_name("mdd-data")
ckpt_vol = modal.Volume.from_name("mdd-checkpoints")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.1",
        "transformers>=4.36",
        "soundfile",
        "pandas",
        "numpy",
    )
)

MODELS = [
    "Model_A_CTC_only",
    "Model_B_top6_CTC",
    "Model_C_full_transformer_CTC",
]


def edit_distance(pred: list, ref: list) -> int:
    """Levenshtein edit distance."""
    n, m = len(pred), len(ref)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if pred[i - 1] == ref[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
    return dp[n][m]


def align_sequences(seq_a: list, seq_b: list):
    """Align two sequences using DP and return aligned pairs.

    Returns list of (a_token, b_token) where None means gap (insertion/deletion).
    """
    n, m = len(seq_a), len(seq_b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if seq_a[i - 1] == seq_b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])

    # Backtrace
    aligned = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and (
            dp[i][j] == dp[i - 1][j - 1] + (0 if seq_a[i - 1] == seq_b[j - 1] else 1)
        ):
            aligned.append((seq_a[i - 1], seq_b[j - 1]))
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            aligned.append((seq_a[i - 1], None))  # deletion from seq_a
            i -= 1
        else:
            aligned.append((None, seq_b[j - 1]))  # insertion in seq_b
            j -= 1

    aligned.reverse()
    return aligned


def compute_mdd_metrics(pred_phones, canonical_phones, actual_phones, phone_labels):
    """Compute MDD metrics using alignment-based comparison.

    Logic:
    - Align predicted sequence with canonical sequence
    - For each aligned position, determine:
      - Ground truth: is this phone mispronounced? (from phone_labels)
      - Prediction: does the model's output differ from canonical?
    - Compute TP/FP/FN/TN for error detection
    """
    # Align predicted with canonical
    aligned_pred_can = align_sequences(pred_phones, canonical_phones)

    # Also align canonical with actual to get ground truth labels per position
    aligned_can_act = align_sequences(canonical_phones, actual_phones)

    # Build a lookup: canonical position → ground truth error status
    # phone_labels correspond to actual_phones positions
    can_pos_error = {}
    can_idx = 0
    label_idx = 0
    for can_token, act_token in aligned_can_act:
        if can_token is not None:
            if label_idx < len(phone_labels):
                is_error = phone_labels[label_idx] != "correct"
                can_pos_error[can_idx] = is_error
            can_idx += 1
        if act_token is not None:
            label_idx += 1

    # Now evaluate: for each canonical position, check if model detected the error
    tp = fp = fn = tn = 0
    can_idx = 0
    for pred_token, can_token in aligned_pred_can:
        if can_token is not None:
            is_error_gt = can_pos_error.get(can_idx, False)
            is_error_pred = (pred_token != can_token)  # None (deletion) or different phone

            if is_error_gt and is_error_pred:
                tp += 1
            elif not is_error_gt and is_error_pred:
                fp += 1
            elif is_error_gt and not is_error_pred:
                fn += 1
            else:
                tn += 1
            can_idx += 1

    return tp, fp, fn, tn


@app.function(
    image=image,
    gpu="A10G",
    timeout=600,
    volumes={"/data": data_vol, "/checkpoints": ckpt_vol},
)
def evaluate_model(model_name: str):
    import torch
    import pandas as pd
    import soundfile as sf

    device = torch.device("cuda")
    model_dir = f"/checkpoints/{model_name}"

    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    # Load phone vocab
    with open(f"{model_dir}/phone_vocab.json") as f:
        phone_vocab = json.load(f)
    idx2phone = {v: k for k, v in phone_vocab.items()}
    blank_id = phone_vocab["<blank>"]
    pad_id = phone_vocab["<pad>"]

    # Load model
    processor = Wav2Vec2Processor.from_pretrained(model_dir)
    model = Wav2Vec2ForCTC.from_pretrained(model_dir).to(device)
    model.eval()

    # Load test set
    df = pd.read_csv("/data/processed/test.csv")
    print(f"[{model_name}] Test samples: {len(df)}")

    total_phones = 0
    total_edit_errors = 0
    total_tp = total_fp = total_fn = total_tn = 0

    with torch.no_grad():
        for idx, row in df.iterrows():
            wav_path = row["wav_path"].replace(
                "/Users/junhuckjung/Desktop/clazy/wav_16k", "/data/wav_16k"
            )
            audio, sr = sf.read(wav_path)

            inputs = processor(audio, sampling_rate=16000, return_tensors="pt", padding=False)
            input_values = inputs.input_values.to(device)

            logits = model(input_values).logits
            pred_ids = torch.argmax(logits, dim=-1)[0].cpu().numpy()

            # CTC decode: collapse repeats, remove blanks
            decoded = []
            prev = -1
            for pid in pred_ids:
                if pid != prev and pid != blank_id and pid != pad_id:
                    decoded.append(pid)
                prev = pid

            pred_phones = [idx2phone.get(i, "<unk>") for i in decoded]

            # Ground truth
            canonical_phones = row["canonical_phones"].split()
            actual_phones = row["actual_phones"].split()
            phone_labels = row["phone_labels"].split()

            # PER: predicted vs actual
            per_errors = edit_distance(pred_phones, actual_phones)
            total_edit_errors += per_errors
            total_phones += len(actual_phones)

            # MDD: alignment-based
            tp, fp, fn, tn = compute_mdd_metrics(
                pred_phones, canonical_phones, actual_phones, phone_labels
            )
            total_tp += tp
            total_fp += fp
            total_fn += fn
            total_tn += tn

    # Metrics
    per = total_edit_errors / total_phones * 100 if total_phones > 0 else 0
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    fpr = total_fp / (total_fp + total_tn) if (total_fp + total_tn) > 0 else 0

    results = {
        "model": model_name,
        "PER": round(per, 2),
        "MDD_precision": round(precision * 100, 2),
        "MDD_recall": round(recall * 100, 2),
        "MDD_F1": round(f1 * 100, 2),
        "FPR": round(fpr * 100, 2),
        "TP": total_tp,
        "FP": total_fp,
        "FN": total_fn,
        "TN": total_tn,
    }

    print(f"\n{'='*50}")
    print(f"  {model_name}")
    print(f"{'='*50}")
    print(f"  PER:           {per:.2f}%")
    print(f"  MDD Precision: {precision*100:.2f}%")
    print(f"  MDD Recall:    {recall*100:.2f}%")
    print(f"  MDD F1:        {f1*100:.2f}%")
    print(f"  FPR:           {fpr*100:.2f}%")
    print(f"  TP={total_tp} FP={total_fp} FN={total_fn} TN={total_tn}")
    print(f"{'='*50}\n")

    return results


@app.local_entrypoint()
def main():
    results = []
    for r in evaluate_model.map(MODELS):
        results.append(r)

    print("\n" + "=" * 70)
    print("  COMPARISON TABLE (v2 — alignment-based MDD)")
    print("=" * 70)
    print(f"{'Model':<35} {'PER':>6} {'Prec':>6} {'Rec':>6} {'F1':>6} {'FPR':>6}")
    print("-" * 70)
    for r in sorted(results, key=lambda x: x["model"]):
        print(f"{r['model']:<35} {r['PER']:>5.1f}% {r['MDD_precision']:>5.1f}% "
              f"{r['MDD_recall']:>5.1f}% {r['MDD_F1']:>5.1f}% {r['FPR']:>5.1f}%")
    print("=" * 70)
