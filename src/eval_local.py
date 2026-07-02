"""Local re-evaluation: mirrors eval_mpl.py logic on both Seen and Unseen sets."""
import json
import sys
import torch
import pandas as pd
import soundfile as sf
from transformers import Wav2Vec2ForCTC, Wav2Vec2FeatureExtractor


def edit_distance(pred, ref):
    n, m = len(pred), len(ref)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): dp[i][0] = i
    for j in range(m + 1): dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if pred[i - 1] == ref[j - 1]: dp[i][j] = dp[i - 1][j - 1]
            else: dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
    return dp[n][m]


def align_sequences(seq_a, seq_b):
    n, m = len(seq_a), len(seq_b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): dp[i][0] = i
    for j in range(m + 1): dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if seq_a[i - 1] == seq_b[j - 1]: dp[i][j] = dp[i - 1][j - 1]
            else: dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
    aligned = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if seq_a[i - 1] == seq_b[j - 1] else 1):
            aligned.append((seq_a[i - 1], seq_b[j - 1])); i -= 1; j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            aligned.append((seq_a[i - 1], None)); i -= 1
        else:
            aligned.append((None, seq_b[j - 1])); j -= 1
    aligned.reverse()
    return aligned


def mdd_metrics(pred_phones, canonical_phones, actual_phones, phone_labels):
    """Match colab notebook's compute_mdd: labels are 1:1 with canonical."""
    pos_err = {i: (phone_labels[i] != "correct")
               for i in range(min(len(canonical_phones), len(phone_labels)))}
    aligned_pred_can = align_sequences(pred_phones, canonical_phones)
    tp = fp = fn = tn = 0
    can_idx = 0
    for pred_token, can_token in aligned_pred_can:
        if can_token is not None:
            is_err_gt = pos_err.get(can_idx, False)
            is_err_pred = (pred_token != can_token)
            if is_err_gt and is_err_pred: tp += 1
            elif not is_err_gt and is_err_pred: fp += 1
            elif is_err_gt and not is_err_pred: fn += 1
            else: tn += 1
            can_idx += 1
    return tp, fp, fn, tn


def evaluate(model_dir, test_csv, wav_remap=None, device="mps"):
    print(f"\n[Loading] {model_dir}")
    model = Wav2Vec2ForCTC.from_pretrained(model_dir).to(device)
    model.eval()
    processor = Wav2Vec2FeatureExtractor.from_pretrained(model_dir)
    with open(f"{model_dir}/phone_vocab.json") as f:
        phone_vocab = json.load(f)
    idx2phone = {v: k for k, v in phone_vocab.items()}
    blank_id = phone_vocab["<blank>"]
    pad_id = phone_vocab["<pad>"]

    df = pd.read_csv(test_csv)
    print(f"[Eval] {test_csv}  rows={len(df)}")
    total_phones = total_edit = 0
    TP = FP = FN = TN = 0

    with torch.no_grad():
        for idx, row in df.iterrows():
            wav_path = row["wav_path"]
            if wav_remap:
                src, dst = wav_remap
                wav_path = wav_path.replace(src, dst)
            audio, sr = sf.read(wav_path)
            inputs = processor(audio, sampling_rate=16000, return_tensors="pt", padding=False)
            logits = model(input_values=inputs.input_values.to(device)).logits
            pred_ids = torch.argmax(logits, dim=-1)[0].cpu().numpy()
            decoded = []
            prev = -1
            for pid in pred_ids:
                if pid != prev and pid != blank_id and pid != pad_id:
                    decoded.append(pid)
                prev = pid
            pred_phones = [idx2phone.get(int(i), "<unk>") for i in decoded]
            canonical = row["canonical_phones"].split()
            actual = row["actual_phones"].split()
            labels = row["phone_labels"].split()
            total_edit += edit_distance(pred_phones, actual)
            total_phones += len(actual)
            tp, fp, fn, tn = mdd_metrics(pred_phones, canonical, actual, labels)
            TP += tp; FP += fp; FN += fn; TN += tn
            if (idx + 1) % 100 == 0:
                print(f"  {idx+1}/{len(df)}")

    per = total_edit / total_phones * 100 if total_phones else 0
    P = TP / (TP + FP) if (TP + FP) else 0
    R = TP / (TP + FN) if (TP + FN) else 0
    F1 = 2 * P * R / (P + R) if (P + R) else 0
    return {"PER": round(per, 2), "P": round(P * 100, 2),
            "R": round(R * 100, 2), "F1": round(F1 * 100, 2)}


if __name__ == "__main__":
    CKPTS = {
        "Model B (KR-4only)": "/Users/junhuckjung/Desktop/clazy/colab_윤아/Model_B_top6_CTC",
        "MPL Round 1": "/Users/junhuckjung/Downloads/MPL_student_round_1",
        "Incremental v1": "/Users/junhuckjung/Downloads/Incremental_v1",
    }
    SEEN = "/Users/junhuckjung/Desktop/clazy/colab_윤아/processed/test.csv"
    UNSEEN = "/Users/junhuckjung/Desktop/clazy/colab/processed/test_unseen.csv"
    UNSEEN_REMAP = ("/content/drive/MyDrive/mdd/mpl_unlabeled",
                    "/Users/junhuckjung/Desktop/clazy/colab/mpl_unlabeled")

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"device = {device}")
    results = {}
    for name, ckpt in CKPTS.items():
        results[name] = {}
        results[name]["Seen"] = evaluate(ckpt, SEEN, device=device)
        results[name]["Unseen"] = evaluate(ckpt, UNSEEN, wav_remap=UNSEEN_REMAP, device=device)

    print("\n" + "=" * 72)
    print(f"{'Model':<18} | {'Seen L2-ARCTIC':<30} | {'Unseen AIHub':<30}")
    print(f"{'':<18} | {'PER':>6} {'P':>6} {'R':>6} {'F1':>6}      | {'PER':>6} {'P':>6} {'R':>6} {'F1':>6}")
    print("-" * 72)
    for name, r in results.items():
        s = r["Seen"]; u = r["Unseen"]
        print(f"{name:<18} | {s['PER']:>6} {s['P']:>6} {s['R']:>6} {s['F1']:>6}      | {u['PER']:>6} {u['P']:>6} {u['R']:>6} {u['F1']:>6}")
