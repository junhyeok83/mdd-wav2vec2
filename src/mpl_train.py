"""
MPL (Momentum Pseudo-Labeling) Training for Wav2Vec2 MDD
=========================================================
Yang et al. Interspeech 2022 방식 참고.

Pipeline:
  1. Teacher (Model B) → unlabeled data에 pseudo-label 생성
  2. Confidence 기반 필터링
  3. Labeled + pseudo-labeled 합쳐서 Student 학습
  4. EMA로 Teacher 업데이트
  5. 2~3회 반복

Usage:
  modal run upload_data.py --include-unlabeled  # 먼저 unlabeled 데이터 업로드
  modal run mpl_train.py                        # 기본 3라운드
  modal run mpl_train.py --n-rounds 1           # 1라운드만 테스트
  modal run mpl_train.py --confidence-threshold -0.5  # threshold 조정
"""

import os
import json
import modal

# ─── Modal Setup ─────────────────────────────────────────────────────────────

app = modal.App("crazycloud-mdd-mpl")

data_vol = modal.Volume.from_name("mdd-data", create_if_missing=True)
ckpt_vol = modal.Volume.from_name("mdd-checkpoints", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.1",
        "torchaudio>=2.1",
        "transformers>=4.36",
        "datasets",
        "soundfile",
        "librosa",
        "pandas",
        "numpy",
        "evaluate",
        "jiwer",
    )
)

# ─── MPL Config ──────────────────────────────────────────────────────────────

MPL_CONFIG = {
    # Model B freeze strategy (preserved)
    "freeze_transformer": True,
    "unfreeze_top_n_layers": 6,
    # Training hyperparameters
    "lr": 3e-5,
    "epochs": 30,
    "batch_size": 4,
    "warmup_ratio": 0.1,
    "patience": 10,
    "dropout": 0.1,
    "weight_decay": 0.01,
    "grad_accum": 4,
    # MPL-specific
    "ema_decay": 0.999,
    "labeled_repeat": 5,
    "min_phones": 3,
}


# ─── Step 1: Pseudo-Label Generation ────────────────────────────────────────

@app.function(
    image=image,
    gpu="A10G",
    timeout=3600,
    volumes={"/data": data_vol, "/checkpoints": ckpt_vol},
)
def generate_pseudo_labels(
    teacher_dir: str,
    round_num: int,
    subsample_n: int = 8000,
    confidence_threshold: float = -0.3,
    seed: int = 42,
) -> dict:
    """Teacher model로 unlabeled data에 pseudo-label 생성 + 필터링."""
    import torch
    import random
    import soundfile as sf
    import pandas as pd
    import numpy as np
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    device = torch.device("cuda")
    print(f"\n{'='*60}")
    print(f"[Round {round_num}] Generating pseudo-labels")
    print(f"Teacher: {teacher_dir}")
    print(f"Subsample: {subsample_n}, Threshold: {confidence_threshold}")
    print(f"{'='*60}\n")

    # Load teacher
    model = Wav2Vec2ForCTC.from_pretrained(teacher_dir).to(device)
    model.eval()
    processor = Wav2Vec2Processor.from_pretrained(teacher_dir)

    with open(f"{teacher_dir}/phone_vocab.json") as f:
        phone_vocab = json.load(f)
    idx2phone = {v: k for k, v in phone_vocab.items()}
    blank_id = phone_vocab["<blank>"]
    pad_id = phone_vocab["<pad>"]

    # List unlabeled files
    training_dir = "/data/Training"
    all_wavs = [
        os.path.join(training_dir, f)
        for f in os.listdir(training_dir)
        if f.endswith(".wav")
    ]
    print(f"Total unlabeled files: {len(all_wavs)}")

    # Subsample
    rng = random.Random(seed + round_num)
    sampled_wavs = rng.sample(all_wavs, min(subsample_n, len(all_wavs)))
    print(f"Subsampled: {len(sampled_wavs)} files")

    # Generate pseudo-labels
    results = []
    skipped_read = 0
    skipped_short = 0

    with torch.no_grad():
        for i, wav_path in enumerate(sampled_wavs):
            if (i + 1) % 500 == 0:
                print(f"  Processed {i+1}/{len(sampled_wavs)}...")

            # Read audio
            try:
                audio, sr = sf.read(wav_path)
                if sr != 16000:
                    # Resample if needed
                    import librosa
                    audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
                if len(audio) < 1600:  # < 0.1s
                    skipped_short += 1
                    continue
            except Exception:
                skipped_read += 1
                continue

            # Forward pass
            inputs = processor(
                audio, sampling_rate=16000, return_tensors="pt", padding=False
            )
            input_values = inputs.input_values.to(device)

            outputs = model(input_values=input_values)
            logits = outputs.logits.squeeze(0)  # (T, V)

            # Confidence: mean log(max(softmax)) over all frames
            log_probs = torch.log_softmax(logits, dim=-1)
            max_log_probs = log_probs.max(dim=-1).values  # (T,)
            confidence = max_log_probs.mean().item()

            # CTC greedy decode
            pred_ids = logits.argmax(dim=-1).cpu().tolist()  # (T,)
            # Collapse repeats + remove blank/pad
            decoded = []
            prev_id = None
            for pid in pred_ids:
                if pid != prev_id:
                    if pid != blank_id and pid != pad_id:
                        phone = idx2phone.get(pid, None)
                        if phone and phone != "<unk>":
                            decoded.append(phone)
                prev_id = pid

            results.append({
                "wav_path": wav_path,
                "pseudo_phones": " ".join(decoded),
                "confidence": confidence,
                "n_phones": len(decoded),
            })

    print(f"\nInference complete. Skipped: {skipped_read} read errors, {skipped_short} too short")

    # Filter by confidence + minimum phone count
    df = pd.DataFrame(results)
    total = len(df)

    df_filtered = df[
        (df["confidence"] >= confidence_threshold) &
        (df["n_phones"] >= MPL_CONFIG["min_phones"])
    ].copy()

    n_accepted = len(df_filtered)
    n_rejected = total - n_accepted

    # Save
    save_dir = f"/checkpoints/mpl_round_{round_num}"
    os.makedirs(save_dir, exist_ok=True)
    csv_path = f"{save_dir}/pseudo_labels.csv"
    df_filtered[["wav_path", "pseudo_phones", "confidence"]].to_csv(csv_path, index=False)

    # Stats
    stats = {
        "round": round_num,
        "total_processed": total,
        "n_accepted": n_accepted,
        "n_rejected": n_rejected,
        "acceptance_rate": n_accepted / max(total, 1),
        "mean_confidence_all": float(df["confidence"].mean()) if total > 0 else 0,
        "mean_confidence_accepted": float(df_filtered["confidence"].mean()) if n_accepted > 0 else 0,
        "confidence_p25": float(df["confidence"].quantile(0.25)) if total > 0 else 0,
        "confidence_p50": float(df["confidence"].quantile(0.50)) if total > 0 else 0,
        "confidence_p75": float(df["confidence"].quantile(0.75)) if total > 0 else 0,
    }

    # Save stats
    with open(f"{save_dir}/stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    ckpt_vol.commit()

    print(f"\n{'='*60}")
    print(f"Pseudo-label generation complete")
    print(f"  Accepted: {n_accepted}/{total} ({stats['acceptance_rate']*100:.1f}%)")
    print(f"  Mean confidence (all): {stats['mean_confidence_all']:.3f}")
    print(f"  Mean confidence (accepted): {stats['mean_confidence_accepted']:.3f}")
    print(f"  Saved to: {csv_path}")
    print(f"{'='*60}\n")

    return stats


# ─── Step 2: Student Training ───────────────────────────────────────────────

@app.function(
    image=image,
    gpu="A10G",
    timeout=14400,
    volumes={"/data": data_vol, "/checkpoints": ckpt_vol},
)
def train_student(
    teacher_dir: str,
    pseudo_csv: str,
    round_num: int,
    ema_decay: float = 0.999,
    max_pseudo: int = 8000,
) -> dict:
    """Labeled + pseudo-labeled로 Student 학습, EMA로 Teacher 업데이트."""
    import torch
    import math
    import copy
    import pandas as pd
    import soundfile as sf
    import numpy as np
    from torch.utils.data import Dataset, DataLoader, ConcatDataset
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor, Wav2Vec2Config

    config = MPL_CONFIG
    lr = config["lr"]
    epochs = config["epochs"]
    batch_size = config["batch_size"]
    warmup_ratio = config["warmup_ratio"]
    patience = config["patience"]
    dropout = config["dropout"]
    weight_decay = config["weight_decay"]
    grad_accum = config["grad_accum"]
    labeled_repeat = config["labeled_repeat"]

    device = torch.device("cuda")
    print(f"\n{'='*60}")
    print(f"[Round {round_num}] Training Student")
    print(f"Teacher: {teacher_dir}")
    print(f"Pseudo-labels: {pseudo_csv}")
    print(f"EMA decay: {ema_decay}")
    print(f"{'='*60}\n")

    # Load vocab
    with open(f"{teacher_dir}/phone_vocab.json") as f:
        phone_vocab = json.load(f)
    num_labels = len(phone_vocab)

    # Load processor
    processor = Wav2Vec2Processor.from_pretrained(teacher_dir)

    # ── Initialize Student from Teacher checkpoint ──
    student = Wav2Vec2ForCTC.from_pretrained(teacher_dir).to(device)

    # Apply freeze strategy (same as Model B)
    student.freeze_feature_encoder()
    for param in student.wav2vec2.encoder.parameters():
        param.requires_grad = False
    for param in student.wav2vec2.feature_projection.parameters():
        param.requires_grad = False
    # Unfreeze top 6 layers
    total_layers = len(student.wav2vec2.encoder.layers)
    start_layer = total_layers - config["unfreeze_top_n_layers"]
    for i in range(start_layer, total_layers):
        for param in student.wav2vec2.encoder.layers[i].parameters():
            param.requires_grad = True
    if hasattr(student.wav2vec2.encoder, 'layer_norm'):
        for param in student.wav2vec2.encoder.layer_norm.parameters():
            param.requires_grad = True

    # ── Teacher (EMA copy, eval mode, no grad) ──
    teacher = copy.deepcopy(student).to(device)
    teacher.eval()
    for param in teacher.parameters():
        param.requires_grad = False

    trainable_params = sum(p.numel() for p in student.parameters() if p.requires_grad)
    print(f"Student trainable params: {trainable_params:,}")

    # ── Datasets ──
    class LabeledDataset(Dataset):
        def __init__(self, csv_path):
            self.df = pd.read_csv(csv_path)
            self.processor = processor
            self.phone_vocab = phone_vocab

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            wav_path = row["wav_path"].replace(
                "/Users/junhuckjung/Desktop/clazy/wav_16k", "/data/wav_16k",
            )
            audio, sr = sf.read(wav_path)
            inputs = self.processor(
                audio, sampling_rate=16000, return_tensors="pt", padding=False
            )
            input_values = inputs.input_values.squeeze(0)
            actual_phones = row["actual_phones"].split()
            labels = [
                self.phone_vocab.get(p, self.phone_vocab["<unk>"])
                for p in actual_phones
            ]
            labels = torch.tensor(labels, dtype=torch.long)
            return input_values, labels

    class PseudoLabeledDataset(Dataset):
        def __init__(self, csv_path):
            self.df = pd.read_csv(csv_path)
            self.processor = processor
            self.phone_vocab = phone_vocab

        def __len__(self):
            return len(self.df)

        def __getitem__(self, idx):
            row = self.df.iloc[idx]
            wav_path = row["wav_path"]
            audio, sr = sf.read(wav_path)
            if sr != 16000:
                import librosa
                audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)

            inputs = self.processor(
                audio, sampling_rate=16000, return_tensors="pt", padding=False
            )
            input_values = inputs.input_values.squeeze(0)
            phones = row["pseudo_phones"].split()
            labels = [
                self.phone_vocab.get(p, self.phone_vocab["<unk>"])
                for p in phones
            ]
            labels = torch.tensor(labels, dtype=torch.long)
            return input_values, labels

    def collate_fn(batch):
        input_values, labels = zip(*batch)
        max_len = max(iv.size(0) for iv in input_values)
        padded_inputs = torch.zeros(len(input_values), max_len)
        attention_mask = torch.zeros(len(input_values), max_len, dtype=torch.long)
        for i, iv in enumerate(input_values):
            padded_inputs[i, : iv.size(0)] = iv
            attention_mask[i, : iv.size(0)] = 1
        max_label_len = max(l.size(0) for l in labels)
        padded_labels = torch.full(
            (len(labels), max_label_len), -100, dtype=torch.long
        )
        for i, l in enumerate(labels):
            padded_labels[i, : l.size(0)] = l
        return padded_inputs, attention_mask, padded_labels

    # Build combined dataset: labeled (repeated) + pseudo-labeled
    labeled_ds = LabeledDataset("/data/processed/train.csv")
    pseudo_ds = PseudoLabeledDataset(pseudo_csv)

    # Cap pseudo-labeled data to avoid excessive training time
    if max_pseudo and len(pseudo_ds) > max_pseudo:
        from torch.utils.data import Subset
        indices = list(range(len(pseudo_ds)))
        import random as _rng
        _rng.Random(42).shuffle(indices)
        pseudo_ds = Subset(pseudo_ds, indices[:max_pseudo])
        print(f"  Pseudo-labeled capped to {max_pseudo}")

    # Repeat labeled data to balance ratio
    repeated_labeled = ConcatDataset([labeled_ds] * labeled_repeat)
    combined_ds = ConcatDataset([repeated_labeled, pseudo_ds])

    train_loader = DataLoader(
        combined_ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=2,
    )

    # Validation on original labeled val set
    val_ds = LabeledDataset("/data/processed/val.csv")
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=2,
    )

    print(f"Labeled (train): {len(labeled_ds)} x {labeled_repeat} = {len(repeated_labeled)}")
    print(f"Pseudo-labeled: {len(pseudo_ds)}")
    print(f"Combined: {len(combined_ds)} samples")
    print(f"Val: {len(val_ds)} samples")

    # ── Optimizer ──
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, student.parameters()),
        lr=lr,
        weight_decay=weight_decay,
    )

    total_steps = epochs * len(train_loader) // grad_accum
    warmup_steps = int(total_steps * warmup_ratio)

    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(
            max(1, total_steps - warmup_steps)
        )
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ── Training Loop ──
    best_val_loss = float("inf")
    no_improve = 0
    student_save_dir = f"/checkpoints/MPL_round_{round_num}"
    teacher_save_dir = f"/checkpoints/MPL_teacher_round_{round_num}"
    os.makedirs(student_save_dir, exist_ok=True)
    os.makedirs(teacher_save_dir, exist_ok=True)

    for epoch in range(epochs):
        student.train()
        train_loss = 0
        optimizer.zero_grad()

        for step, (inputs, mask, labels) in enumerate(train_loader):
            inputs = inputs.to(device)
            mask = mask.to(device)
            labels = labels.to(device)

            outputs = student(input_values=inputs, attention_mask=mask, labels=labels)
            loss = outputs.loss / grad_accum
            loss.backward()
            train_loss += outputs.loss.item()

            if (step + 1) % grad_accum == 0 or (step + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

                # EMA update teacher
                with torch.no_grad():
                    for t_param, s_param in zip(
                        teacher.parameters(), student.parameters()
                    ):
                        t_param.data.mul_(ema_decay).add_(
                            s_param.data, alpha=1 - ema_decay
                        )

        avg_train_loss = train_loss / len(train_loader)

        # Validate
        student.eval()
        val_loss = 0
        with torch.no_grad():
            for inputs, mask, labels in val_loader:
                inputs = inputs.to(device)
                mask = mask.to(device)
                labels = labels.to(device)
                outputs = student(
                    input_values=inputs, attention_mask=mask, labels=labels
                )
                val_loss += outputs.loss.item()

        avg_val_loss = val_loss / len(val_loader)
        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch+1}/{epochs} | "
            f"Train: {avg_train_loss:.4f} | Val: {avg_val_loss:.4f} | "
            f"LR: {current_lr:.2e}"
        )

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            no_improve = 0
            # Save student
            student.save_pretrained(student_save_dir)
            processor.save_pretrained(student_save_dir)
            with open(f"{student_save_dir}/phone_vocab.json", "w") as f:
                json.dump(phone_vocab, f, indent=2, ensure_ascii=False)
            # Save EMA teacher
            teacher.save_pretrained(teacher_save_dir)
            processor.save_pretrained(teacher_save_dir)
            with open(f"{teacher_save_dir}/phone_vocab.json", "w") as f:
                json.dump(phone_vocab, f, indent=2, ensure_ascii=False)
            print(f"  -> Best model saved (val_loss={best_val_loss:.4f})")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  Early stopping at epoch {epoch+1}")
                break

        ckpt_vol.commit()

    print(f"\n{'='*60}")
    print(f"[Round {round_num}] Training complete")
    print(f"Best val loss: {best_val_loss:.4f}")
    print(f"Student saved: {student_save_dir}")
    print(f"EMA Teacher saved: {teacher_save_dir}")
    print(f"{'='*60}\n")

    return {
        "round": round_num,
        "best_val_loss": float(best_val_loss),
        "student_dir": student_save_dir,
        "teacher_dir": teacher_save_dir,
    }


# ─── Step 3: Evaluation (alignment-based, same as evaluate.py) ──────────────

def _edit_distance(pred: list, ref: list) -> int:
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


def _align_sequences(seq_a: list, seq_b: list):
    """Align two sequences using DP. Returns list of (a_token, b_token) pairs."""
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
            aligned.append((seq_a[i - 1], None))
            i -= 1
        else:
            aligned.append((None, seq_b[j - 1]))
            j -= 1
    aligned.reverse()
    return aligned


def _compute_mdd_metrics(pred_phones, canonical_phones, actual_phones, phone_labels):
    """Alignment-based MDD evaluation (identical to evaluate.py)."""
    aligned_pred_can = _align_sequences(pred_phones, canonical_phones)
    aligned_can_act = _align_sequences(canonical_phones, actual_phones)

    # Build lookup: canonical position → ground truth error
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

    # Evaluate per canonical position
    tp = fp = fn = tn = 0
    can_idx = 0
    for pred_token, can_token in aligned_pred_can:
        if can_token is not None:
            is_error_gt = can_pos_error.get(can_idx, False)
            is_error_pred = (pred_token != can_token)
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
def evaluate_round(model_dir: str) -> dict:
    """PER + alignment-based MDD metrics on test set (same logic as evaluate.py)."""
    import torch
    import pandas as pd
    import soundfile as sf
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    device = torch.device("cuda")
    print(f"\nEvaluating: {model_dir}")

    model = Wav2Vec2ForCTC.from_pretrained(model_dir).to(device)
    model.eval()
    processor = Wav2Vec2Processor.from_pretrained(model_dir)

    with open(f"{model_dir}/phone_vocab.json") as f:
        phone_vocab = json.load(f)
    idx2phone = {v: k for k, v in phone_vocab.items()}
    blank_id = phone_vocab["<blank>"]
    pad_id = phone_vocab["<pad>"]

    test_df = pd.read_csv("/data/processed/test.csv")

    total_phones = 0
    total_edit_errors = 0
    total_tp = total_fp = total_fn = total_tn = 0

    with torch.no_grad():
        for _, row in test_df.iterrows():
            wav_path = row["wav_path"].replace(
                "/Users/junhuckjung/Desktop/clazy/wav_16k", "/data/wav_16k",
            )
            audio, sr = sf.read(wav_path)
            inputs = processor(
                audio, sampling_rate=16000, return_tensors="pt", padding=False
            )
            input_values = inputs.input_values.to(device)

            logits = model(input_values=input_values).logits
            pred_ids = torch.argmax(logits, dim=-1)[0].cpu().numpy()

            # CTC decode
            decoded = []
            prev = -1
            for pid in pred_ids:
                if pid != prev and pid != blank_id and pid != pad_id:
                    decoded.append(pid)
                prev = pid
            pred_phones = [idx2phone.get(int(i), "<unk>") for i in decoded]

            # Ground truth
            canonical_phones = row["canonical_phones"].split()
            actual_phones = row["actual_phones"].split()
            phone_labels = row["phone_labels"].split()

            # PER: predicted vs actual
            per_errors = _edit_distance(pred_phones, actual_phones)
            total_edit_errors += per_errors
            total_phones += len(actual_phones)

            # MDD: alignment-based
            tp, fp, fn, tn = _compute_mdd_metrics(
                pred_phones, canonical_phones, actual_phones, phone_labels
            )
            total_tp += tp
            total_fp += fp
            total_fn += fn
            total_tn += tn

    per = total_edit_errors / total_phones * 100 if total_phones > 0 else 0
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    fpr = total_fp / (total_fp + total_tn) if (total_fp + total_tn) > 0 else 0

    results = {
        "model_dir": model_dir,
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

    print(f"  PER: {results['PER']}%")
    print(f"  MDD Precision: {results['MDD_precision']}%")
    print(f"  MDD Recall: {results['MDD_recall']}%")
    print(f"  MDD F1: {results['MDD_F1']}%")
    print(f"  FPR: {results['FPR']}%")

    return results


# ─── Step 4: Confidence Analysis (Optional Utility) ─────────────────────────

@app.function(
    image=image,
    gpu="A10G",
    timeout=1200,
    volumes={"/data": data_vol, "/checkpoints": ckpt_vol},
)
def analyze_confidence(teacher_dir: str, sample_n: int = 2000) -> dict:
    """Unlabeled 데이터의 confidence 분포 분석 (threshold 튜닝용)."""
    import torch
    import random
    import soundfile as sf
    import numpy as np
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    device = torch.device("cuda")
    model = Wav2Vec2ForCTC.from_pretrained(teacher_dir).to(device)
    model.eval()
    processor = Wav2Vec2Processor.from_pretrained(teacher_dir)

    training_dir = "/data/Training"
    all_wavs = [
        os.path.join(training_dir, f)
        for f in os.listdir(training_dir)
        if f.endswith(".wav")
    ]

    rng = random.Random(42)
    sampled = rng.sample(all_wavs, min(sample_n, len(all_wavs)))

    confidences = []
    n_phones_list = []

    with open(f"{teacher_dir}/phone_vocab.json") as f:
        phone_vocab = json.load(f)
    blank_id = phone_vocab["<blank>"]
    pad_id = phone_vocab["<pad>"]
    idx2phone = {v: k for k, v in phone_vocab.items()}

    with torch.no_grad():
        for wav_path in sampled:
            try:
                audio, sr = sf.read(wav_path)
                if sr != 16000:
                    import librosa
                    audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
                if len(audio) < 1600:
                    continue
            except Exception:
                continue

            inputs = processor(
                audio, sampling_rate=16000, return_tensors="pt", padding=False
            )
            input_values = inputs.input_values.to(device)
            outputs = model(input_values=input_values)
            logits = outputs.logits.squeeze(0)

            log_probs = torch.log_softmax(logits, dim=-1)
            confidence = log_probs.max(dim=-1).values.mean().item()
            confidences.append(confidence)

            # Count decoded phones
            pred_ids = logits.argmax(dim=-1).cpu().tolist()
            decoded = []
            prev_id = None
            for pid in pred_ids:
                if pid != prev_id:
                    if pid != blank_id and pid != pad_id:
                        decoded.append(pid)
                prev_id = pid
            n_phones_list.append(len(decoded))

    confidences = np.array(confidences)
    n_phones_arr = np.array(n_phones_list)

    result = {
        "n_samples": len(confidences),
        "confidence_mean": float(confidences.mean()),
        "confidence_std": float(confidences.std()),
        "confidence_p10": float(np.percentile(confidences, 10)),
        "confidence_p25": float(np.percentile(confidences, 25)),
        "confidence_p50": float(np.percentile(confidences, 50)),
        "confidence_p75": float(np.percentile(confidences, 75)),
        "confidence_p90": float(np.percentile(confidences, 90)),
        "mean_n_phones": float(n_phones_arr.mean()),
        "pct_below_3_phones": float((n_phones_arr < 3).mean() * 100),
    }

    print(f"\nConfidence Analysis ({len(confidences)} samples):")
    print(f"  Mean: {result['confidence_mean']:.3f} +/- {result['confidence_std']:.3f}")
    print(f"  P10/P25/P50/P75/P90: "
          f"{result['confidence_p10']:.3f} / {result['confidence_p25']:.3f} / "
          f"{result['confidence_p50']:.3f} / {result['confidence_p75']:.3f} / "
          f"{result['confidence_p90']:.3f}")
    print(f"  Mean phones decoded: {result['mean_n_phones']:.1f}")
    print(f"  < 3 phones: {result['pct_below_3_phones']:.1f}%")

    return result


# ─── Server-side Orchestration (runs entirely on Modal) ──────────────────────

@app.function(
    image=image,
    gpu="A10G",
    timeout=36000,  # 10 hours max
    volumes={"/data": data_vol, "/checkpoints": ckpt_vol},
)
def run_mpl_pipeline(
    n_rounds: int = 3,
    initial_teacher: str = "MPL_teacher_round_1",
    subsample_start: int = 8000,
    confidence_threshold: float = -0.18,
    ema_decay: float = 0.999,
) -> dict:
    """
    Full MPL pipeline running server-side (no local connection dependency).
    All generate/train/evaluate calls happen in-process on the same GPU.
    """
    import torch
    import math
    import copy
    import random
    import pandas as pd
    import soundfile as sf
    import numpy as np
    from torch.utils.data import Dataset, DataLoader, ConcatDataset
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

    device = torch.device("cuda")

    print(f"\n{'#'*60}")
    print(f"# MPL Pipeline (server-side): {n_rounds} rounds")
    print(f"# Initial teacher: {initial_teacher}")
    print(f"# Subsample: {subsample_start} (x round_num)")
    print(f"# Confidence threshold: {confidence_threshold}")
    print(f"# EMA decay: {ema_decay}")
    print(f"# GPU: {torch.cuda.get_device_name(0)}")
    print(f"{'#'*60}\n")

    teacher_dir = f"/checkpoints/{initial_teacher}"
    all_results = []

    for round_num in range(1, n_rounds + 1):
        subsample_n = subsample_start * round_num

        print(f"\n{'━'*60}")
        print(f"  ROUND {round_num}/{n_rounds}")
        print(f"{'━'*60}")

        # ── Step A: Generate pseudo-labels ──
        print(f"\n[Round {round_num}] Generating pseudo-labels...")

        # Load teacher
        teacher_model = Wav2Vec2ForCTC.from_pretrained(teacher_dir).to(device)
        teacher_model.eval()
        processor = Wav2Vec2Processor.from_pretrained(teacher_dir)

        with open(f"{teacher_dir}/phone_vocab.json") as f:
            phone_vocab = json.load(f)
        idx2phone = {v: k for k, v in phone_vocab.items()}
        blank_id = phone_vocab["<blank>"]
        pad_id = phone_vocab["<pad>"]
        num_labels = len(phone_vocab)

        # List and subsample unlabeled files
        training_dir = "/data/Training"
        all_wavs = [
            os.path.join(training_dir, f)
            for f in os.listdir(training_dir)
            if f.endswith(".wav")
        ]
        rng = random.Random(42 + round_num)
        sampled_wavs = rng.sample(all_wavs, min(subsample_n, len(all_wavs)))
        print(f"  Subsampled: {len(sampled_wavs)} from {len(all_wavs)} total")

        # Inference
        results_pl = []
        skipped = 0
        with torch.no_grad():
            for i, wav_path in enumerate(sampled_wavs):
                if (i + 1) % 1000 == 0:
                    print(f"  Processed {i+1}/{len(sampled_wavs)}...")
                try:
                    audio, sr = sf.read(wav_path)
                    if sr != 16000:
                        import librosa
                        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
                    if len(audio) < 1600:
                        skipped += 1
                        continue
                except Exception:
                    skipped += 1
                    continue

                inputs = processor(audio, sampling_rate=16000, return_tensors="pt", padding=False)
                input_values = inputs.input_values.to(device)
                outputs = teacher_model(input_values=input_values)
                logits = outputs.logits.squeeze(0)

                log_probs = torch.log_softmax(logits, dim=-1)
                confidence = log_probs.max(dim=-1).values.mean().item()

                pred_ids = logits.argmax(dim=-1).cpu().tolist()
                decoded = []
                prev_id = None
                for pid in pred_ids:
                    if pid != prev_id:
                        if pid != blank_id and pid != pad_id:
                            phone = idx2phone.get(pid, None)
                            if phone and phone != "<unk>":
                                decoded.append(phone)
                    prev_id = pid

                results_pl.append({
                    "wav_path": wav_path,
                    "pseudo_phones": " ".join(decoded),
                    "confidence": confidence,
                    "n_phones": len(decoded),
                })

        # Filter
        df_pl = pd.DataFrame(results_pl)
        df_filtered = df_pl[
            (df_pl["confidence"] >= confidence_threshold) &
            (df_pl["n_phones"] >= MPL_CONFIG["min_phones"])
        ].copy()

        n_accepted = len(df_filtered)
        pl_stats = {
            "total": len(df_pl),
            "accepted": n_accepted,
            "rate": n_accepted / max(len(df_pl), 1),
            "mean_conf": float(df_pl["confidence"].mean()) if len(df_pl) > 0 else 0,
        }

        save_dir = f"/checkpoints/mpl_round_{round_num}"
        os.makedirs(save_dir, exist_ok=True)
        pseudo_csv = f"{save_dir}/pseudo_labels.csv"
        df_filtered[["wav_path", "pseudo_phones", "confidence"]].to_csv(pseudo_csv, index=False)

        with open(f"{save_dir}/stats.json", "w") as f:
            json.dump(pl_stats, f, indent=2)
        ckpt_vol.commit()

        print(f"  Pseudo-labels: {n_accepted}/{len(df_pl)} accepted ({pl_stats['rate']*100:.1f}%)")
        print(f"  Skipped: {skipped}")

        if n_accepted < 100:
            print("  WARNING: Too few pseudo-labels. Stopping.")
            break

        # Free teacher from GPU before training
        del teacher_model
        torch.cuda.empty_cache()

        # ── Step B: Train student ──
        print(f"\n[Round {round_num}] Training student...")

        config = MPL_CONFIG
        student = Wav2Vec2ForCTC.from_pretrained(teacher_dir).to(device)

        # Apply freeze strategy
        student.freeze_feature_encoder()
        for param in student.wav2vec2.encoder.parameters():
            param.requires_grad = False
        for param in student.wav2vec2.feature_projection.parameters():
            param.requires_grad = False
        total_layers = len(student.wav2vec2.encoder.layers)
        start_layer = total_layers - config["unfreeze_top_n_layers"]
        for i in range(start_layer, total_layers):
            for param in student.wav2vec2.encoder.layers[i].parameters():
                param.requires_grad = True
        if hasattr(student.wav2vec2.encoder, 'layer_norm'):
            for param in student.wav2vec2.encoder.layer_norm.parameters():
                param.requires_grad = True

        # EMA teacher
        teacher = copy.deepcopy(student).to(device)
        teacher.eval()
        for param in teacher.parameters():
            param.requires_grad = False

        trainable_params = sum(p.numel() for p in student.parameters() if p.requires_grad)
        print(f"  Student trainable params: {trainable_params:,}")

        # Datasets
        class _LabeledDataset(Dataset):
            def __init__(self, csv_path):
                self.df = pd.read_csv(csv_path)
            def __len__(self):
                return len(self.df)
            def __getitem__(self, idx):
                row = self.df.iloc[idx]
                wav_path = row["wav_path"].replace(
                    "/Users/junhuckjung/Desktop/clazy/wav_16k", "/data/wav_16k",
                )
                audio, sr = sf.read(wav_path)
                inp = processor(audio, sampling_rate=16000, return_tensors="pt", padding=False)
                input_values = inp.input_values.squeeze(0)
                phones = row["actual_phones"].split()
                labels = [phone_vocab.get(p, phone_vocab["<unk>"]) for p in phones]
                return input_values, torch.tensor(labels, dtype=torch.long)

        class _PseudoDataset(Dataset):
            def __init__(self, csv_path):
                self.df = pd.read_csv(csv_path)
            def __len__(self):
                return len(self.df)
            def __getitem__(self, idx):
                row = self.df.iloc[idx]
                audio, sr = sf.read(row["wav_path"])
                if sr != 16000:
                    import librosa
                    audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)
                inp = processor(audio, sampling_rate=16000, return_tensors="pt", padding=False)
                input_values = inp.input_values.squeeze(0)
                phones = row["pseudo_phones"].split()
                labels = [phone_vocab.get(p, phone_vocab["<unk>"]) for p in phones]
                return input_values, torch.tensor(labels, dtype=torch.long)

        def _collate(batch):
            input_values, labels = zip(*batch)
            max_len = max(iv.size(0) for iv in input_values)
            padded_inputs = torch.zeros(len(input_values), max_len)
            attention_mask = torch.zeros(len(input_values), max_len, dtype=torch.long)
            for i, iv in enumerate(input_values):
                padded_inputs[i, :iv.size(0)] = iv
                attention_mask[i, :iv.size(0)] = 1
            max_label_len = max(l.size(0) for l in labels)
            padded_labels = torch.full((len(labels), max_label_len), -100, dtype=torch.long)
            for i, l in enumerate(labels):
                padded_labels[i, :l.size(0)] = l
            return padded_inputs, attention_mask, padded_labels

        labeled_ds = _LabeledDataset("/data/processed/train.csv")
        pseudo_ds = _PseudoDataset(pseudo_csv)
        repeated_labeled = ConcatDataset([labeled_ds] * config["labeled_repeat"])
        combined_ds = ConcatDataset([repeated_labeled, pseudo_ds])

        train_loader = DataLoader(combined_ds, batch_size=config["batch_size"],
                                  shuffle=True, collate_fn=_collate, num_workers=2)
        val_ds = _LabeledDataset("/data/processed/val.csv")
        val_loader = DataLoader(val_ds, batch_size=config["batch_size"],
                                shuffle=False, collate_fn=_collate, num_workers=2)

        print(f"  Labeled: {len(labeled_ds)} x {config['labeled_repeat']} = {len(repeated_labeled)}")
        print(f"  Pseudo: {len(pseudo_ds)}, Combined: {len(combined_ds)}, Val: {len(val_ds)}")

        # Optimizer
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, student.parameters()),
            lr=config["lr"], weight_decay=config["weight_decay"],
        )
        total_steps = config["epochs"] * len(train_loader) // config["grad_accum"]
        warmup_steps = int(total_steps * config["warmup_ratio"])

        def lr_lambda(step):
            if step < warmup_steps:
                return float(step) / float(max(1, warmup_steps))
            progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        # Training loop
        best_val_loss = float("inf")
        no_improve = 0
        student_save_dir = f"/checkpoints/MPL_round_{round_num}"
        teacher_save_dir = f"/checkpoints/MPL_teacher_round_{round_num}"
        os.makedirs(student_save_dir, exist_ok=True)
        os.makedirs(teacher_save_dir, exist_ok=True)

        for epoch in range(config["epochs"]):
            student.train()
            train_loss = 0
            optimizer.zero_grad()

            for step, (inp, mask, lab) in enumerate(train_loader):
                inp, mask, lab = inp.to(device), mask.to(device), lab.to(device)
                outputs = student(input_values=inp, attention_mask=mask, labels=lab)
                loss = outputs.loss / config["grad_accum"]
                loss.backward()
                train_loss += outputs.loss.item()

                if (step + 1) % config["grad_accum"] == 0 or (step + 1) == len(train_loader):
                    torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    # EMA update
                    with torch.no_grad():
                        for t_p, s_p in zip(teacher.parameters(), student.parameters()):
                            t_p.data.mul_(ema_decay).add_(s_p.data, alpha=1 - ema_decay)

            avg_train = train_loss / len(train_loader)

            student.eval()
            val_loss = 0
            with torch.no_grad():
                for inp, mask, lab in val_loader:
                    inp, mask, lab = inp.to(device), mask.to(device), lab.to(device)
                    out = student(input_values=inp, attention_mask=mask, labels=lab)
                    val_loss += out.loss.item()
            avg_val = val_loss / len(val_loader)

            print(f"  Epoch {epoch+1}/{config['epochs']} | "
                  f"Train: {avg_train:.4f} | Val: {avg_val:.4f} | "
                  f"LR: {optimizer.param_groups[0]['lr']:.2e}")

            if avg_val < best_val_loss:
                best_val_loss = avg_val
                no_improve = 0
                student.save_pretrained(student_save_dir)
                processor.save_pretrained(student_save_dir)
                with open(f"{student_save_dir}/phone_vocab.json", "w") as f_v:
                    json.dump(phone_vocab, f_v, indent=2, ensure_ascii=False)
                teacher.save_pretrained(teacher_save_dir)
                processor.save_pretrained(teacher_save_dir)
                with open(f"{teacher_save_dir}/phone_vocab.json", "w") as f_v:
                    json.dump(phone_vocab, f_v, indent=2, ensure_ascii=False)
                print(f"    -> Best model saved (val_loss={best_val_loss:.4f})")
            else:
                no_improve += 1
                if no_improve >= config["patience"]:
                    print(f"    Early stopping at epoch {epoch+1}")
                    break

            ckpt_vol.commit()

        train_result = {"best_val_loss": float(best_val_loss)}
        print(f"  Training complete. Best val loss: {best_val_loss:.4f}")

        # Free student/teacher before evaluation
        del student, teacher
        torch.cuda.empty_cache()

        # ── Step C: Evaluate ──
        print(f"\n[Round {round_num}] Evaluating...")

        eval_model = Wav2Vec2ForCTC.from_pretrained(student_save_dir).to(device)
        eval_model.eval()

        test_df = pd.read_csv("/data/processed/test.csv")
        total_phones = 0
        total_edit_errors = 0
        total_tp = total_fp = total_fn = total_tn = 0

        with torch.no_grad():
            for _, row in test_df.iterrows():
                wav_path = row["wav_path"].replace(
                    "/Users/junhuckjung/Desktop/clazy/wav_16k", "/data/wav_16k",
                )
                audio, sr = sf.read(wav_path)
                inp = processor(audio, sampling_rate=16000, return_tensors="pt", padding=False)
                input_values = inp.input_values.to(device)

                logits = eval_model(input_values=input_values).logits
                pred_ids = torch.argmax(logits, dim=-1)[0].cpu().numpy()

                decoded = []
                prev = -1
                for pid in pred_ids:
                    if pid != prev and pid != blank_id and pid != pad_id:
                        decoded.append(pid)
                    prev = pid
                pred_phones = [idx2phone.get(int(i), "<unk>") for i in decoded]

                canonical_phones = row["canonical_phones"].split()
                actual_phones = row["actual_phones"].split()
                phone_labels = row["phone_labels"].split()

                total_edit_errors += _edit_distance(pred_phones, actual_phones)
                total_phones += len(actual_phones)

                tp, fp, fn, tn = _compute_mdd_metrics(
                    pred_phones, canonical_phones, actual_phones, phone_labels
                )
                total_tp += tp
                total_fp += fp
                total_fn += fn
                total_tn += tn

        per = total_edit_errors / total_phones * 100 if total_phones > 0 else 0
        precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
        recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        eval_result = {
            "PER": round(per, 2),
            "MDD_F1": round(f1 * 100, 2),
            "MDD_precision": round(precision * 100, 2),
            "MDD_recall": round(recall * 100, 2),
        }
        print(f"  PER: {eval_result['PER']}%, F1: {eval_result['MDD_F1']}%")

        del eval_model
        torch.cuda.empty_cache()

        all_results.append({
            "round": round_num,
            "pseudo_labels": pl_stats,
            "training": train_result,
            "evaluation": eval_result,
        })

        # Update teacher for next round
        teacher_dir = teacher_save_dir

    # Save final summary
    summary = {
        "baseline": {"PER": 25.6, "MDD_F1": 37.8},
        "rounds": all_results,
    }
    with open("/checkpoints/mpl_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    ckpt_vol.commit()

    # Print summary
    print(f"\n\n{'='*60}")
    print("MPL PIPELINE COMPLETE")
    print(f"{'='*60}")
    print(f"\n{'Round':<8}{'PER':<10}{'F1':<10}{'Val Loss':<12}{'Pseudo-N':<10}")
    print("-" * 50)
    print(f"{'Base':<8}{'25.6%':<10}{'37.8%':<10}{'---':<12}{'---':<10}")
    for r in all_results:
        rn = r["round"]
        per = r["evaluation"]["PER"]
        f1 = r["evaluation"]["MDD_F1"]
        vl = r["training"]["best_val_loss"]
        pn = r["pseudo_labels"]["accepted"]
        print(f"{rn:<8}{per}%{'':<6}{f1}%{'':<6}{vl:<12.4f}{pn:<10}")
    print(f"{'='*60}")

    return summary


# ─── Local Entrypoint ────────────────────────────────────────────────────────

@app.local_entrypoint()
def main(
    step: str = "all",
    round_num: int = 1,
    teacher: str = "MPL_teacher_round_1",
    subsample_n: int = 16000,
    confidence_threshold: float = -0.18,
    ema_decay: float = 0.999,
):
    """Run MPL steps individually to avoid timeout.

    Usage:
      modal run mpl_train.py --step pseudo --teacher MPL_teacher_round_1
      modal run mpl_train.py --step train --teacher MPL_teacher_round_1 --round-num 2
      modal run mpl_train.py --step eval --round-num 2
      modal run mpl_train.py --step all --teacher MPL_teacher_round_1 --round-num 2
    """
    teacher_dir = f"/checkpoints/{teacher}"

    if step in ("pseudo", "all"):
        print(f">>> Step 1: Generating pseudo-labels (teacher={teacher})...")
        stats = generate_pseudo_labels.remote(
            teacher_dir=teacher_dir,
            round_num=round_num,
            subsample_n=subsample_n,
            confidence_threshold=confidence_threshold,
        )
        print(f">>> Pseudo-label stats: {stats}")

    if step in ("train", "all"):
        pseudo_csv = f"/checkpoints/mpl_round_{round_num}/pseudo_labels.csv"
        print(f">>> Step 2: Training student (round {round_num})...")
        result = train_student.remote(
            teacher_dir=teacher_dir,
            pseudo_csv=pseudo_csv,
            round_num=round_num,
            ema_decay=ema_decay,
        )
        print(f">>> Training result: {result}")

    if step in ("eval", "all"):
        model_dir = f"/checkpoints/MPL_round_{round_num}"
        print(f">>> Step 3: Evaluating {model_dir}...")
        metrics = evaluate_round.remote(model_dir=model_dir)
        print(f">>> Eval result: {metrics}")
