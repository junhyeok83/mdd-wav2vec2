# 학습 파이프라인 & 평가 지표

## 1. 학습 파이프라인

### 1-1. 전체 흐름

```mermaid
flowchart TD
    A["wav2vec2-base<br/>(Pre-trained)"] --> B["Model B<br/>L2-ARCTIC 6 speakers<br/>(Base CTC ckpt)"]
    B --> C["Teacher 학습<br/>L2-ARCTIC 4 화자 + AIHub labeled<br/>top-6 layers + CTC head<br/>50 ep · lr 3e-5 · bs 8"]
    C --> D{"MPL Loop<br/>(Momentum Pseudo-Labeling)"}
    D -->|"Round 1"| E1["Pseudo-label<br/>AIHub 8k unlabeled<br/>conf ≥ -0.3"]
    E1 --> F1["Student 학습<br/>labeled×5 + pseudo<br/>30 ep · lr 3e-5"]
    F1 --> G1["EMA Teacher<br/>τ ← 0.999·τ + 0.001·s"]
    G1 -->|"Round 2"| E2["Pseudo-label<br/>AIHub 16k unlabeled"]
    E2 --> F2["Student 학습"]
    F2 --> G2["EMA Teacher"]
    G1 --> H["MPL Round 1 ckpt<br/>★ 최종 채택"]
    G2 --> I["MPL Round 2 ckpt"]

    style H fill:#d4edda,stroke:#28a745,stroke-width:3px
    style A fill:#f0f0f0
    style B fill:#f0f0f0
```

### 1-2. 단계별 상세

| Stage | Input | Trainable | 데이터 규모 | 비고 |
|---|---|---|---|---|
| **Model B** | wav2vec2-base | top-6 + CTC | L2-ARCTIC 6 speakers | 이전 단계 산출물 |
| **Teacher** | Model B | top-6 + CTC | L2-ARCTIC 4 + AIHub labeled | 한국어 화자 적응 |
| **MPL Round k** | Teacher / EMA_{k-1} | top-6 + CTC | labeled×5 + pseudo(8k·k) | Self-training |

### 1-3. MPL 의사 라벨 생성 규칙

각 unlabeled utterance $x$에 대해:

$$
\text{pseudo}(x) = \mathrm{CTC\text{-}greedy}\big(f_{\theta_\tau}(x)\big)
$$

채택 조건:
$$
\frac{1}{T}\sum_{t=1}^{T} \log p_{t,\hat{y}_t} \;\geq\; -0.3
\quad\land\quad |\mathrm{pseudo}(x)| \geq 3
$$

- $\theta_\tau$: EMA teacher 파라미터
- $T$: 출력 프레임 수
- 평균 로그 우도가 임계값 이상이고, 최소 3 phone 이상인 경우만 학습에 사용

### 1-4. EMA 업데이트 (Round 종료 시)

$$
\theta_\tau \;\leftarrow\; \alpha \,\theta_\tau \;+\; (1-\alpha)\,\theta_s,
\qquad \alpha = 0.999
$$

다음 라운드의 의사 라벨러는 이 EMA teacher.

---

## 2. 평가 지표

평가는 두 축으로 진행: **PER**(음소 인식 정확도) + **MDD F1**(오발음 탐지 정확도).

### 2-1. PER — Phoneme Error Rate

$$
\mathrm{PER} \;=\; \frac{\mathrm{Lev}(\hat{P},\, A)}{|A|} \times 100\,(\%)
$$

- $\hat{P} = (\hat{p}_1, \dots, \hat{p}_n)$: 모델 예측 phone 시퀀스 (CTC greedy decode)
- $A = (a_1, \dots, a_m)$: 실제 발음 phone 시퀀스 (annotated)
- $\mathrm{Lev}(\cdot,\cdot)$: Levenshtein edit distance (substitution / deletion / insertion 각각 비용 1)

낮을수록 좋음.

### 2-2. MDD Precision · Recall · F1

오발음을 **canonical phone 위치 단위**로 판단하는 분류 문제.

**Step 1. 정답 라벨 결정**
canonical phone $c_i$에 대해, annotator가 부여한 $\ell_i$ 기준:

$$
y_i = \mathbb{1}[\ell_i \neq \text{“correct”}]
$$

(`substitution`, `deletion` 등은 모두 오발음으로 간주)

**Step 2. 예측 결정**
예측 phone 시퀀스 $\hat{P}$를 canonical $C$에 정렬 후, 정렬에서 $c_i$와 매칭된 토큰 $\hat{p}_{\pi(i)}$가 다르면 오발음:

$$
\hat{y}_i = \mathbb{1}[\hat{p}_{\pi(i)} \neq c_i]
$$

**Step 3. Confusion matrix 집계**

|  | $\hat{y}=1$ (오발음 예측) | $\hat{y}=0$ (정상 예측) |
|---|---|---|
| $y=1$ (실제 오발음) | TP | FN |
| $y=0$ (실제 정상) | FP | TN |

**Step 4. 지표**

$$
\mathrm{Precision} = \frac{TP}{TP+FP}, \qquad
\mathrm{Recall} = \frac{TP}{TP+FN}
$$

$$
\mathrm{F1} = \frac{2 \cdot \mathrm{Precision} \cdot \mathrm{Recall}}{\mathrm{Precision} + \mathrm{Recall}}
$$

$$
\mathrm{FPR} = \frac{FP}{FP+TN} \quad \text{(정상 발음을 오발음으로 잘못 잡는 비율)}
$$

### 2-3. 정렬 함수 $\pi$

$\hat{P}$와 $C$의 정렬은 edit-distance DP의 backtrace로 얻음. 매칭/대치는 $(\hat{p}_j, c_i)$ 쌍, 삽입은 $(\hat{p}_j, \varnothing)$, 삭제는 $(\varnothing, c_i)$. MDD 지표는 $c_i \neq \varnothing$인 위치에서만 집계.

---

## 3. 최종 모델 (MPL Round 1) 성능 요약

| Test set | PER | Precision | Recall | F1 |
|---|---|---|---|---|
| **Seen** (L2-ARCTIC 4 spk) | 18.00 | 39.96 | 62.29 | 48.68 |
| **Unseen** (AIHub 신규 화자) | 17.06 | 74.14 | 62.92 | 68.07 |

(Incremental v1 대비: Unseen F1 +2.72, PER -1.45 — 일반화 우위로 R1 채택)
