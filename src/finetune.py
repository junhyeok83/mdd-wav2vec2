"""
wav2vec2 Fine-tuning for MDD — 3 Freeze Strategies on Modal (v2)
=================================================================
Model A: CNN frozen + Transformer frozen → CTC head only
Model B: CNN frozen + bottom 6 layers frozen → top 6 layers + CTC head
Model C: CNN frozen → all Transformer layers + CTC head

v2 changes:
  - Per-model hyperparameters (LR, epochs, warmup, dropout)
  - Model A: higher LR (5e-3) + more epochs (100) — tiny param count needs aggressive LR
  - Model B: same as v1 but with warmup
  - Model C: low LR (1e-5) + warmup + higher dropout — prevent overfitting on 600 samples
  - Linear warmup + cosine decay scheduler
  - Gradient accumulation for effective larger batch
  - Early stopping with patience

Usage:
  modal run finetune.py --model-type A
  modal run finetune.py --model-type B
  modal run finetune.py --model-type C
  modal run finetune.py --model-type all
"""

import os
import json
import modal

# ─── Modal Setup ─────────────────────────────────────────────────────────────

app = modal.App("crazycloud-mdd")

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

# ─── Per-model configs ──────────────────────────────────────────��───────────

FREEZE_CONFIGS = {
    "A": {
        "name": "Model_A_CTC_only",
        "freeze_transformer": True,
        "unfreeze_top_n_layers": 0,
        # Tiny param count → aggressive LR, many epochs
        "lr": 5e-3,
        "epochs": 100,
        "batch_size": 16,
        "warmup_ratio": 0.1,
        "patience": 20,
        "dropout": 0.1,
        "weight_decay": 0.0,
        "grad_accum": 1,
    },
    "B": {
        "name": "Model_B_v2_12spk",
        "freeze_transformer": True,
        "unfreeze_top_n_layers": 6,
        "lr": 3e-5,
        "epochs": 50,
        "batch_size": 8,
        "warmup_ratio": 0.1,
        "patience": 10,
        "dropout": 0.1,
        "weight_decay": 0.01,
        "grad_accum": 2,
    },
    "C": {
        "name": "Model_C_full_transformer_CTC",
        "freeze_transformer": False,
        "unfreeze_top_n_layers": None,
        # Full model on tiny data → very conservative
        "lr": 1e-5,
        "epochs": 50,
        "batch_size": 4,
        "warmup_ratio": 0.15,
        "patience": 10,
        "dropout": 0.3,
        "weight_decay": 0.01,
        "grad_accum": 4,
    },
}


@app.function(
    image=image,
    gpu="A10G",
    timeout=7200,
    volumes={"/data": data_vol, "/checkpoints": ckpt_vol},
)
def train(model_type: str = "A"):
    import torch
    import math
    import pandas as pd
    import soundfile as sf
    import numpy as np
    from torch.utils.data import Dataset, DataLoader
    from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor, Wav2Vec2Config

    config = FREEZE_CONFIGS[model_type]
    lr = config["lr"]
    epochs = config["epochs"]
    batch_size = config["batch_size"]
    warmup_ratio = config["warmup_ratio"]
    patience = config["patience"]
    dropout = config["dropout"]
    weight_decay = config["weight_decay"]
    grad_accum = config["grad_accum"]

    print(f"\n{'='*60}")
    print(f"Training {config['name']} (v2)")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Epochs: {epochs}, LR: {lr}, Batch: {batch_size}x{grad_accum}")
    print(f"Warmup: {warmup_ratio}, Dropout: {dropout}, Patience: {patience}")
    print(f"{'='*60}\n")

    # ── Load vocab ──
    with open("/data/processed/phone_vocab.json") as f:
        phone_vocab = json.load(f)
    idx2phone = {v: k for k, v in phone_vocab.items()}
    num_labels = len(phone_vocab)
    print(f"Phone vocab: {num_labels} labels")

    # ── Load model with custom dropout ──
    base_config = Wav2Vec2Config.from_pretrained("facebook/wav2vec2-base")
    base_config.hidden_dropout = dropout
    base_config.attention_dropout = dropout
    base_config.feat_proj_dropout = dropout
    base_config.final_dropout = dropout
    base_config.ctc_loss_reduction = "mean"
    base_config.pad_token_id = phone_vocab["<pad>"]
    base_config.vocab_size = num_labels

    processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-base")
    model = Wav2Vec2ForCTC.from_pretrained(
        "facebook/wav2vec2-base",
        config=base_config,
        ignore_mismatched_sizes=True,
    )

    # ── Apply freeze strategy ──
    model.freeze_feature_encoder()

    if config["freeze_transformer"]:
        for param in model.wav2vec2.encoder.parameters():
            param.requires_grad = False
        # Also freeze feature projection and positional encoding
        for param in model.wav2vec2.feature_projection.parameters():
            param.requires_grad = False

        if config["unfreeze_top_n_layers"] and config["unfreeze_top_n_layers"] > 0:
            total_layers = len(model.wav2vec2.encoder.layers)
            start_layer = total_layers - config["unfreeze_top_n_layers"]
            for i in range(start_layer, total_layers):
                for param in model.wav2vec2.encoder.layers[i].parameters():
                    param.requires_grad = True
            # Also unfreeze layer norm after encoder
            if hasattr(model.wav2vec2.encoder, 'layer_norm'):
                for param in model.wav2vec2.encoder.layer_norm.parameters():
                    param.requires_grad = True

    # Report
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total params: {total_params:,}")
    print(f"Trainable params: {trainable_params:,} ({trainable_params/total_params*100:.1f}%)")

    device = torch.device("cuda")
    model.to(device)

    # ── Dataset ──
    class MDDDataset(Dataset):
        def __init__(self, csv_path, processor, phone_vocab):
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
            labels = []
            for p in actual_phones:
                if p in self.phone_vocab:
                    labels.append(self.phone_vocab[p])
                else:
                    labels.append(self.phone_vocab["<unk>"])
            labels = torch.tensor(labels, dtype=torch.long)
            return input_values, labels

    def collate_fn(batch):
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

    train_dataset = MDDDataset("/data/processed/train.csv", processor, phone_vocab)
    val_dataset = MDDDataset("/data/processed/val.csv", processor, phone_vocab)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        collate_fn=collate_fn, num_workers=2,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=2,
    )
    print(f"Train: {len(train_dataset)} samples, Val: {len(val_dataset)} samples")

    # ── Optimizer with warmup + cosine decay ──
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=weight_decay,
    )

    total_steps = epochs * len(train_loader) // grad_accum
    warmup_steps = int(total_steps * warmup_ratio)

    def lr_lambda(current_step):
        if current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ── Training Loop with early stopping ──
    best_val_loss = float("inf")
    no_improve = 0
    save_dir = f"/checkpoints/{config['name']}"
    os.makedirs(save_dir, exist_ok=True)
    global_step = 0

    for epoch in range(epochs):
        model.train()
        train_loss = 0
        optimizer.zero_grad()

        for step, (inputs, mask, labels) in enumerate(train_loader):
            inputs = inputs.to(device)
            mask = mask.to(device)
            labels = labels.to(device)

            outputs = model(input_values=inputs, attention_mask=mask, labels=labels)
            loss = outputs.loss / grad_accum
            loss.backward()
            train_loss += outputs.loss.item()

            if (step + 1) % grad_accum == 0 or (step + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

        avg_train_loss = train_loss / len(train_loader)

        # Validate
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for inputs, mask, labels in val_loader:
                inputs = inputs.to(device)
                mask = mask.to(device)
                labels = labels.to(device)
                outputs = model(input_values=inputs, attention_mask=mask, labels=labels)
                val_loss += outputs.loss.item()

        avg_val_loss = val_loss / len(val_loader)
        current_lr = optimizer.param_groups[0]['lr']

        print(f"Epoch {epoch+1}/{epochs} | "
              f"Train: {avg_train_loss:.4f} | Val: {avg_val_loss:.4f} | "
              f"LR: {current_lr:.2e}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            no_improve = 0
            model.save_pretrained(save_dir)
            processor.save_pretrained(save_dir)
            with open(f"{save_dir}/phone_vocab.json", "w") as f:
                json.dump(phone_vocab, f, indent=2, ensure_ascii=False)
            print(f"  -> Best model saved (val_loss={best_val_loss:.4f})")
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"  Early stopping at epoch {epoch+1} (patience={patience})")
                break

        ckpt_vol.commit()

    print(f"\n{'='*60}")
    print(f"Training complete: {config['name']}")
    print(f"Best val loss: {best_val_loss:.4f}")
    print(f"{'='*60}")

    return {"model": config["name"], "best_val_loss": best_val_loss}


# ─── Entrypoint ──────────────────────────────────────────────────────────────

@app.local_entrypoint()
def main(model_type: str = "A"):
    if model_type == "all":
        for mt in ["A", "B", "C"]:
            print(f"\n>>> Starting Model {mt}...")
            result = train.remote(model_type=mt)
            print(f">>> Result: {result}")
    else:
        if model_type not in FREEZE_CONFIGS:
            raise ValueError(f"model_type must be A, B, C, or all — got {model_type}")
        result = train.remote(model_type=model_type)
        print(f"\nResult: {result}")
