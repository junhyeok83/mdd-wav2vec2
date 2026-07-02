"""
MDD Inference Server — Modal serve
====================================
AI팀 ↔ 개발팀 연동 가이드 형식에 맞춘 API.

입력: { audio_base64, word, pronunciation_tag, phoneme }
출력: { word, is_correct, errors, per }

Usage:
  modal serve server.py        # dev (hot-reload)
  modal deploy server.py       # production
"""

import json
import modal

app = modal.App("crazycloud-mdd-server")

data_vol = modal.Volume.from_name("mdd-data")
ckpt_vol = modal.Volume.from_name("mdd-checkpoints")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.1",
        "transformers>=4.36",
        "soundfile",
        "numpy",
        "fastapi[standard]",
        "eng-to-ipa",
    )
)

DEFAULT_MODEL = "MPL_student_round_1"

# ─── IPA → ARPAbet 변환 테이블 ──────────────────────────────────────────────

IPA_TO_ARPABET = {
    # Vowels
    "i": "IY1", "ɪ": "IH1", "e": "EY1", "ɛ": "EH1", "æ": "AE1",
    "ɑ": "AA1", "ɔ": "AO1", "o": "OW1", "ʊ": "UH1", "u": "UW1",
    "ʌ": "AH1", "ə": "AH0", "ɝ": "ER1", "ɚ": "ER0",
    # Diphthongs
    "aɪ": "AY1", "aʊ": "AW1", "ɔɪ": "OY1", "eɪ": "EY1", "oʊ": "OW1",
    # Consonants
    "p": "P", "b": "B", "t": "T", "d": "D", "k": "K", "ɡ": "G", "g": "G",
    "f": "F", "v": "V", "θ": "TH", "ð": "DH", "s": "S", "z": "Z",
    "ʃ": "SH", "ʒ": "ZH", "h": "HH", "m": "M", "n": "N", "ŋ": "NG",
    "l": "L", "ɹ": "R", "r": "R", "w": "W", "j": "Y",
    "tʃ": "CH", "dʒ": "JH",
    # Flap
    "ɾ": "D",
}

# Multi-char IPA tokens (match longest first)
_IPA_DIGRAPHS = sorted(
    [k for k in IPA_TO_ARPABET if len(k) > 1],
    key=len, reverse=True,
)


def ipa_to_arpabet(ipa_str: str) -> list[str]:
    """Convert IPA string (e.g. '/raɪs/') to ARPAbet phone list."""
    # Strip slashes, brackets, spaces
    ipa = ipa_str.strip().strip("/[]")
    ipa = ipa.replace("ˈ", "").replace("ˌ", "").replace("ː", "")

    phones = []
    i = 0
    while i < len(ipa):
        # Skip whitespace
        if ipa[i] in " .":
            i += 1
            continue

        matched = False
        # Try digraphs first
        for digraph in _IPA_DIGRAPHS:
            if ipa[i:i+len(digraph)] == digraph:
                phones.append(IPA_TO_ARPABET[digraph])
                i += len(digraph)
                matched = True
                break

        if not matched:
            ch = ipa[i]
            if ch in IPA_TO_ARPABET:
                phones.append(IPA_TO_ARPABET[ch])
            # else: skip unknown characters
            i += 1

    return phones


def word_to_arpabet(word: str) -> list[str] | None:
    """Try to convert word to ARPAbet using eng_to_ipa."""
    try:
        import eng_to_ipa as ipa
        ipa_str = ipa.convert(word.lower())
        if ipa_str and ipa_str != word.lower():
            return ipa_to_arpabet(ipa_str)
    except Exception:
        pass
    return None


# ─── Alignment ──────────────────────────────────────────────────────────────

def align_sequences(seq_a: list, seq_b: list):
    """DP alignment returning (a_token, b_token) pairs."""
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


def _edit_distance(pred: list, ref: list) -> int:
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


def _predict_word(service, audio_bytes: bytes, req) -> dict:
    canonical_phones = None
    if req.phoneme:
        canonical_phones = ipa_to_arpabet(req.phoneme)
    if not canonical_phones and req.word:
        canonical_phones = word_to_arpabet(req.word)

    result = service.predict.remote(audio_bytes, canonical_phones)
    return {
        "mode": "word",
        "word": req.word,
        "is_correct": result["is_correct"],
        "errors": result["errors"],
        "per": result["per"],
    }


def _predict_sentence(service, audio_bytes: bytes, req) -> dict:
    canonical_phones: list[str] = []
    boundaries: list[tuple[int, int]] = []
    word_canonicals: list[list[str]] = []
    for w in req.words:
        phones = ipa_to_arpabet(w.phoneme) if w.phoneme else None
        if not phones:
            phones = word_to_arpabet(w.text) or []
        start = len(canonical_phones)
        canonical_phones.extend(phones)
        boundaries.append((start, len(canonical_phones)))
        word_canonicals.append(phones)

    result = service.predict.remote(audio_bytes, canonical_phones)
    pred_phones = result.get("predicted_phones", [])

    aligned = align_sequences(pred_phones, canonical_phones)

    n_words = len(req.words)
    word_errors: list[list[dict]] = [[] for _ in range(n_words)]
    word_pred: list[list[str]] = [[] for _ in range(n_words)]

    def word_idx_for(ci: int) -> int:
        for wi, (s, e) in enumerate(boundaries):
            if s <= ci < e:
                return wi
        return max(n_words - 1, 0)

    can_idx = 0
    for pred_tok, can_tok in aligned:
        if can_tok is not None:
            wi = word_idx_for(can_idx)
            if pred_tok is None:
                word_errors[wi].append({"type": "deletion", "expected": can_tok, "got": None})
            else:
                word_pred[wi].append(pred_tok)
                if pred_tok != can_tok:
                    word_errors[wi].append({"type": "substitution", "expected": can_tok, "got": pred_tok})
            can_idx += 1
        else:
            ci = can_idx if can_idx < len(canonical_phones) else max(len(canonical_phones) - 1, 0)
            wi = word_idx_for(ci) if canonical_phones else 0
            word_pred[wi].append(pred_tok)
            word_errors[wi].append({"type": "insertion", "expected": None, "got": pred_tok})

    words_out = []
    for i, w in enumerate(req.words):
        can_len = max(len(word_canonicals[i]), 1)
        edit = _edit_distance(word_pred[i], word_canonicals[i])
        words_out.append({
            "text": w.text,
            "is_correct": len(word_errors[i]) == 0,
            "errors": word_errors[i],
            "per": round(edit / can_len * 100, 1),
        })

    return {
        "mode": "sentence",
        "sentence": req.sentence or " ".join(w.text for w in req.words),
        "is_correct": result["is_correct"],
        "errors": result["errors"],
        "per": result["per"],
        "words": words_out,
    }


# ─── MDD Service ────────────────────────────────────────────────────────────

@app.cls(
    image=image,
    gpu="T4",
    cpu=2,
    memory=4096,
    volumes={"/data": data_vol, "/checkpoints": ckpt_vol},
    min_containers=0,
    max_containers=4,
    scaledown_window=300,
)
class MDDService:
    model_name: str = DEFAULT_MODEL

    @modal.enter()
    def load_model(self):
        import torch
        from transformers import Wav2Vec2ForCTC, Wav2Vec2FeatureExtractor

        model_dir = f"/checkpoints/{self.model_name}"

        with open(f"{model_dir}/phone_vocab.json") as f:
            self.phone_vocab = json.load(f)
        self.idx2phone = {v: k for k, v in self.phone_vocab.items()}
        self.blank_id = self.phone_vocab["<blank>"]
        self.pad_id = self.phone_vocab["<pad>"]

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = Wav2Vec2FeatureExtractor.from_pretrained(model_dir)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_dir).to(self.device)
        self.model.eval()
        print(f"Loaded {self.model_name} on {self.device}")

    @modal.method()
    def predict(self, audio_bytes: bytes, canonical_phones: list[str] | None = None):
        import torch
        import soundfile as sf
        import io
        import numpy as np

        # Read audio
        audio, sr = sf.read(io.BytesIO(audio_bytes))
        if len(audio.shape) > 1:
            audio = audio.mean(axis=1)  # stereo → mono
        # Resample to 16kHz if needed
        if sr != 16000:
            duration = len(audio) / sr
            target_len = int(duration * 16000)
            audio = np.interp(
                np.linspace(0, len(audio) - 1, target_len),
                np.arange(len(audio)),
                audio,
            )

        # Inference
        inputs = self.processor(
            audio, sampling_rate=16000, return_tensors="pt", padding=False
        )
        input_values = inputs.input_values.to(self.device)

        with torch.no_grad():
            logits = self.model(input_values).logits
            pred_ids = torch.argmax(logits, dim=-1)[0].cpu().numpy()

        # CTC decode
        decoded = []
        prev = -1
        for pid in pred_ids:
            if pid != prev and pid != self.blank_id and pid != self.pad_id:
                decoded.append(pid)
            prev = pid

        pred_phones = [self.idx2phone.get(i, "<unk>") for i in decoded]

        # Build alignment-based diagnosis
        errors = []
        if canonical_phones:
            aligned = align_sequences(pred_phones, canonical_phones)
            for pred_tok, can_tok in aligned:
                if can_tok is None:
                    errors.append({
                        "type": "insertion",
                        "expected": None,
                        "got": pred_tok,
                    })
                elif pred_tok is None:
                    errors.append({
                        "type": "deletion",
                        "expected": can_tok,
                        "got": None,
                    })
                elif pred_tok != can_tok:
                    errors.append({
                        "type": "substitution",
                        "expected": can_tok,
                        "got": pred_tok,
                    })

        # PER calculation
        per = 0.0
        if canonical_phones:
            edit_dist = _edit_distance(pred_phones, canonical_phones)
            per = round(edit_dist / max(len(canonical_phones), 1) * 100, 1)

        return {
            "is_correct": len(errors) == 0,
            "errors": errors,
            "per": per,
            "predicted_phones": pred_phones,
            "canonical_phones": canonical_phones or [],
        }


# ─── FastAPI Web App ────────────────────────────────────────────────────────

@app.function(
    image=image,
    volumes={"/data": data_vol, "/checkpoints": ckpt_vol},
)
@modal.asgi_app()
def web():
    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel

    api = FastAPI(title="MDD API", description="Mispronunciation Detection & Diagnosis")
    api.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    service = MDDService()

    class WordSpec(BaseModel):
        text: str
        phoneme: str = ""

    class PredictRequest(BaseModel):
        audio_base64: str
        word: str = ""
        pronunciation_tag: str = ""
        phoneme: str = ""
        sentence: str = ""
        words: list[WordSpec] | None = None

    @api.get("/health")
    async def health():
        return {"status": "ok", "model": DEFAULT_MODEL}

    @api.post("/predict")
    async def predict(req: PredictRequest):
        """
        Word mode  : { audio_base64, word, phoneme? }
        Sentence mode: { audio_base64, sentence, words:[{text, phoneme?}, ...] }
        """
        import base64

        audio_bytes = base64.b64decode(req.audio_base64)

        if req.words:
            return _predict_sentence(service, audio_bytes, req)
        return _predict_word(service, audio_bytes, req)

    @api.get("/vocab")
    async def vocab():
        """Return the phone vocabulary."""
        with open("/data/processed/phone_vocab.json") as f:
            return json.load(f)

    return api
