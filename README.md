# MDD-wav2vec2: 한국어 학습자 오발음 탐지 시스템

**wav2vec2** 기반의 **Mispronunciation Detection & Diagnosis (MDD)** 파이프라인입니다.
한국어 화자의 영어 발음 오류를 phone 단위로 탐지·진단합니다.

- **베이스 모델**: `facebook/wav2vec2-base`
- **파인튜닝 전략**: 3가지 freeze 전략 비교 (A / B / C)
- **자기지도 확장**: Momentum Pseudo-Labeling (MPL) 기반 self-training
- **인프라**: Modal Labs (GPU 원격 실행 + Volume 스토리지)
- **서빙**: FastAPI + Modal serve (`audio_base64 → phone-level 오류 판정`)

> 이 저장소는 개인 포트폴리오 목적으로, 코드·아키텍처·실험 결과 중심으로 정리되어 있습니다.
> 원본 오디오 데이터 및 체크포인트는 라이선스·프라이버시 이슈로 포함하지 않습니다.

---

## 1. 아키텍처 개요

![MPL Pipeline](docs/figures/mpl_round1_pipeline.png)

```
wav2vec2-base
      │
      ▼
Model B (L2-ARCTIC 6 speakers, CTC ckpt)
      │
      ▼
Teacher   ← L2-ARCTIC 4 화자 + AIHub labeled  (top-6 layer + CTC head)
      │
      ▼
MPL Loop  (Momentum Pseudo-Labeling)
   ├─ Pseudo-label AIHub 8k unlabeled   (conf ≥ -0.3)
   ├─ Student 학습 (labeled ×5 + pseudo)
   └─ EMA Teacher   τ ← 0.999·τ + 0.001·s
      │
      ▼
MPL Round 1 ckpt  ★ 최종 채택
```

전체 흐름과 수식은 [`docs/pipeline_and_metrics.md`](docs/pipeline_and_metrics.md), 세부 아키텍처는 [`docs/MDD_Model_Architecture.pdf`](docs/MDD_Model_Architecture.pdf) 참고.

---

## 2. 3가지 Freeze 전략 비교

| | Model A | **Model B** | Model C |
|---|---|---|---|
| Freeze | CNN + Transformer | CNN + bottom 6 | CNN only |
| Trainable | ~0.3% (CTC head) | ~50% (top 6 + CTC) | ~95.6% |
| LR | 5e-3 | 3e-5 | 1e-5 |
| Epochs | 100 | 50 | 50 |
| Dropout | 0.1 | 0.1 | 0.3 |
| Best val loss | 2.53 | **1.50** | 3.82 (발산) |

**Test set (92 utterances)**

| Metric | Model A | **Model B** | Model C |
|--------|---------|-------------|---------|
| PER ↓ | 74.9% | **25.6%** | 100.0% |
| MDD Precision | 11.5% | **25.9%** | 9.1% |
| MDD Recall | 95.5% | 70.3% | 100.0% |
| MDD F1 | 20.5% | **37.8%** | 16.7% |
| FPR ↓ | 73.7% | **20.2%** | 100.0% |

→ **Model B가 baseline으로 채택**. 이후 MPL 자기지도 학습으로 성능 개선.

자세한 결과와 해석: [`docs/results.md`](docs/results.md)

![Freeze Comparison](docs/figures/fig1_freeze_comparison.png)
![Final Results](docs/figures/fig2_final_results.png)

---

## 3. 평가 지표

**PER (Phoneme Error Rate)** — Levenshtein 거리 기반, 음소 인식 정확도.

$$
\mathrm{PER} = \frac{\mathrm{Lev}(\hat{P}, A)}{|A|} \times 100 \, (\%)
$$

**MDD F1** — canonical vs actual 정렬 후 phone 단위 오류 탐지의 Precision/Recall.

수식 유도는 [`docs/pipeline_and_metrics.md`](docs/pipeline_and_metrics.md) §2 참고.

---

## 4. 저장소 구조

```
mdd-wav2vec2/
├── src/
│   ├── preprocess.py         # L2-ARCTIC/AIHub → CTC train manifest 생성
│   ├── finetune.py           # 3 freeze 전략 fine-tune (Modal Labs)
│   ├── mpl_train.py          # Momentum Pseudo-Labeling self-training loop
│   ├── evaluate.py           # PER + MDD F1 (원격)
│   ├── eval_local.py         # 로컬 평가
│   ├── eval_mpl.py           # MPL 라운드별 평가
│   ├── server.py             # Modal serve — inference API
│   ├── test_api.py           # API 호출 예시
│   ├── resample_audio.py     # 16kHz 리샘플링
│   └── draw_mpl_v4.py        # 파이프라인 다이어그램 렌더링
├── notebooks/
│   └── mdd_finetune_colab.ipynb   # Colab 원격 학습
├── configs/
│   └── phone_vocab.json      # 122개 phone vocab (ARPAbet + stress)
└── docs/
    ├── pipeline_and_metrics.md
    ├── results.md
    ├── MDD_Model_Architecture.pdf
    └── figures/
```

---

## 5. Reproduce

### 5-1. 환경

```bash
pip install -r requirements.txt
modal setup   # Modal Labs 계정 필요
```

### 5-2. 데이터 전처리

L2-ARCTIC WAV(16kHz) + phone 어노테이션 → CTC training manifest.

```bash
python src/preprocess.py \
  --wav_dir data/wav_16k \
  --label_dir data/labels \
  --out_dir data/processed
```

### 5-3. Fine-tune (3 freeze 전략)

```bash
modal run src/finetune.py --model-type B      # 개별
modal run src/finetune.py --model-type all    # A/B/C 순차
```

### 5-4. MPL self-training

```bash
modal run src/mpl_train.py --rounds 2 --unlabeled-per-round 8000
```

### 5-5. 평가

```bash
modal run src/evaluate.py --ckpt MPL_student_round_1
```

### 5-6. Serve

```bash
modal serve src/server.py       # dev
modal deploy src/server.py      # prod
python src/test_api.py          # 요청 예시
```

**API 스펙**

요청:
```json
{
  "audio_base64": "...",
  "word": "friendly",
  "pronunciation_tag": "F R EH1 N D L IY0",
  "phoneme": "F R EH1 N D L IY0"
}
```

응답:
```json
{
  "word": "friendly",
  "is_correct": false,
  "errors": [{"index": 2, "expected": "EH1", "actual": "AE1", "type": "substitution"}],
  "per": 14.3
}
```

---

## 6. 한계 및 향후 과제

1. **데이터 부족** — 4 화자 · 600 utterance (~35분). wav2vec2 fine-tuning 규모로는 작음.
2. **에러 클래스 불균형** — correct 90.1% vs error 9.9%. 편향 완화 필요 (focal loss / oversampling).
3. **정렬 기반 평가의 한계** — ASR 오류와 실제 발음 오류의 구분이 phone alignment에 의존.
4. **한국어 학습자 특유 오류** — /r-l/, /f-p/, /θ-s/ 등 K-English 특성 반영한 targeted evaluation 필요.

---

## 7. 사용 기술 스택

- **Model**: `transformers` (wav2vec2), PyTorch, torchaudio
- **Training**: Modal Labs (A100/T4), gradient accumulation, linear warmup + cosine decay, early stopping
- **Self-training**: Momentum EMA teacher (τ=0.999), CTC greedy pseudo-label + confidence filtering
- **Serving**: FastAPI, Modal serve
- **Grapheme→Phoneme**: `eng-to-ipa` + IPA→ARPAbet 매핑 테이블 (server 내장)

---

## 8. License

MIT — [`LICENSE`](LICENSE) 참고.

원본 데이터셋 라이선스:
- **L2-ARCTIC** — 연구 목적으로 CMU에서 배포
- **AIHub** — 한국지능정보사회진흥원 이용약관에 따름
