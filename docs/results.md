# MDD Model Evaluation Results

## Overview

- **Task:** Mispronunciation Detection & Diagnosis (MDD)
- **Base model:** wav2vec2-base (facebook/wav2vec2-base)
- **Data:** L2-ARCTIC Korean speakers 4명 (HJK, HKK, YDCK, YKWK)
  - 600 annotated utterances (150/speaker), 35.4분
  - Phone vocab: 82 labels
  - Split: train 420 / val 88 / test 92
  - Error distribution: correct 90.1%, substitution 7.9%, deletion 1.5%, addition 0.5%

## 3 Freeze Strategies

| | Model A | Model B | Model C |
|---|---|---|---|
| **Strategy** | CNN+Transformer frozen, CTC head only | CNN+bottom6 frozen, top6+CTC | CNN frozen, full Transformer+CTC |
| **Trainable params** | ~0.3% | ~50% | ~95.6% |
| **LR** | 5e-3 | 3e-5 | 1e-5 |
| **Epochs** | 100 | 50 | 50 |
| **Batch size** | 16 | 8x2 (grad accum) | 4x4 (grad accum) |
| **Dropout** | 0.1 | 0.1 | 0.3 |
| **Best val loss** | 2.53 | 1.50 | 3.82 |
| **Early stop** | - | - | epoch 40/50 |

## Test Set Results (92 utterances)

| Metric | Model A | Model B | Model C |
|--------|---------|---------|---------|
| **PER** | 74.9% | **25.6%** | 100.0% |
| **MDD Precision** | 11.5% | **25.9%** | 9.1% |
| **MDD Recall** | 95.5% | 70.3% | 100.0% |
| **MDD F1** | 20.5% | **37.8%** | 16.7% |
| **FPR** | 73.7% | **20.2%** | 100.0% |
| TP | 235 | 173 | 246 |
| FP | 1808 | 495 | 2455 |
| FN | 11 | 73 | 0 |
| TN | 647 | 1960 | 0 |

## Analysis

### Model B (Best)
- PER 25.6%로 phone recognition 자체는 어느 정도 동작
- Precision 25.9%로 오탐이 많음 (4번 중 3번 오탐)
- Recall 70.3%로 실제 오류의 30%를 놓침
- FPR 20.2%로 3개 모델 중 가장 낮음

### Model A (CTC head only)
- Transformer가 완전 frozen이라 phone recognition 자체가 약함 (PER 74.9%)
- Recall은 95.5%로 높지만, 거의 모든 것을 "오류"로 판단 (FPR 73.7%)

### Model C (Full Transformer)
- 600개 샘플에 95.6% 파라미터를 학습 → 완전 과적합/발산
- PER 100%, FPR 100% — 모든 phone을 틀리게 인식
- val loss도 3.82로 수렴 실패

## Limitations

1. **데이터 부족**: 600 utterances (35분)는 wav2vec2 fine-tuning에 매우 적음
2. **에러 불균형**: correct 90.1% vs error 9.9% — 모델이 편향되기 쉬움
3. **평가 방식**: alignment 기반 MDD 평가는 ASR 오류와 실제 발음 오류를 구분하기 어려움
