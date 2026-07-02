"""MPL_Round 1 — 3-step storytelling diagram (v4).

Story flow
  ① Base 모델 학습 : Labeled 데이터 → wav2vec 2.0 학습 → "Model B" 완성
  ② MPL 학습       : Model B → Teacher 로 투입,
                     Teacher ↔ Student 상호작용 (pseudo-label / EMA)
  ③ 결과           : MPL Round 1  (PER 17 % · F1 68 %)
"""
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch

mpl.rcParams['font.family'] = 'Apple SD Gothic Neo'
mpl.rcParams['axes.unicode_minus'] = False

W, H = 18.0, 12.0
fig, ax = plt.subplots(figsize=(W, H))
ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')
fig.patch.set_facecolor('#FFFFFF'); ax.set_facecolor('#FFFFFF')

# ── Palette ──────────────────────────────────────────────────────────────
C_TEXT    = '#22272E'
C_SUB     = '#5B6470'
C_MUTED   = '#828B98'
C_SECTION = '#2E3947'
C_ACCENT  = '#2B6CB0'

C_BEIGE   = '#F5E6D3'; E_BEIGE   = '#C29A6B'   # data (labeled / result)
C_PINK    = '#F5D5D5'; E_PINK    = '#C58A8A'   # unlabeled
C_BLUE    = '#DDE7F2'; E_BLUE    = '#7A95B5'   # teacher / base model
C_PURPLE  = '#E0DAEC'; E_PURPLE  = '#9686B5'   # pseudo-label
C_MINT    = '#D5EAE0'; E_MINT    = '#7AAE93'   # student
C_GOLD    = '#F2D8A8'; E_GOLD    = '#B5905A'   # Model B highlight
C_LIGHT   = '#F7FAFC'

# ── Helpers ──────────────────────────────────────────────────────────────
def box(x, y, w, h, fc, ec, radius=0.20, lw=1.5, z=3):
    ax.add_patch(FancyBboxPatch(
        (x - w/2, y - h/2), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={radius}",
        linewidth=lw, edgecolor=ec, facecolor=fc, zorder=z))

def text(x, y, s, size=10, color=None, bold=False, italic=False,
         ha='center', va='center', linespacing=1.5, z=5):
    style = 'italic' if italic else 'normal'
    ax.text(x, y, s, ha=ha, va=va, fontsize=size,
            fontweight='bold' if bold else 'normal',
            color=color or C_TEXT, style=style,
            linespacing=linespacing, zorder=z)

def arrow(x1, y1, x2, y2, rad=0.0, color='#4A5568', lw=1.8,
          dashed=False, z=4, head=20):
    ls = (0, (4, 3)) if dashed else '-'
    ax.add_patch(FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle='-|>', mutation_scale=head,
        color=color, linewidth=lw,
        connectionstyle=f"arc3,rad={rad}",
        linestyle=ls, zorder=z))

def chip(x, y, s, color, size=10, bg='white'):
    ax.text(x, y, s, ha='center', va='center',
            fontsize=size, color=color,
            fontweight='bold', style='italic',
            bbox=dict(boxstyle='round,pad=0.30',
                      facecolor=bg, edgecolor='none', alpha=0.95),
            zorder=7)

# ══════════════════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════════════════
text(W/2, 11.55, 'MPL_Round 1', size=28, bold=True)
text(W/2, 11.05,
     'Base 모델 학습  →  Teacher ↔ Student 상호작용  →  결과',
     size=13, color=C_SUB, italic=True)
ax.add_patch(Rectangle((W/2 - 1.6, 11.30), 3.2, 0.04,
                       facecolor=C_ACCENT, edgecolor='none', zorder=4))

# ══════════════════════════════════════════════════════════════════════════
# STEP ①  BASE 모델 학습   (y ≈ 8.6 ~ 10.6)
# ══════════════════════════════════════════════════════════════════════════
text(0.5, 10.55,
     '①   Base 모델 학습  ·  Labeled 데이터로 supervised CTC 학습',
     size=15, bold=True, color=C_SECTION, ha='left')

PY1 = 9.55  # row center for step 1

# Labeled (input)
box(2.40, PY1, 3.20, 1.70, C_BEIGE, E_BEIGE)
text(2.40, PY1 + 0.50, 'Labeled 데이터', size=14, bold=True, color='#8C6A3D')
text(2.40, PY1 + 0.05,
     'L2-ARCTIC 4명  600\n+  AIHub  2,000',
     size=10.5, color=C_SUB, linespacing=1.55)
text(2.40, PY1 - 0.55,
     '=  2,600  utterances',
     size=11, color=C_TEXT, bold=True)

# Arrow with chip
arrow(4.05, PY1, 6.30, PY1, lw=2.0, color='#7B8794')
chip(5.18, PY1 + 0.30, 'supervised CTC 학습', '#3A5470', size=10)

# wav2vec 2.0 model
box(7.95, PY1, 3.30, 1.70, C_BLUE, E_BLUE)
text(7.95, PY1 + 0.50, 'wav2vec 2.0', size=14, bold=True, color='#3F6396')
text(7.95, PY1 + 0.15, '95M params', size=10, color=C_SUB)
text(7.95, PY1 - 0.20,
     'CNN  +  Transformer 하위 6층  :  FROZEN',
     size=9.5, color=C_MUTED)
text(7.95, PY1 - 0.50,
     '상위 6 Transformer  +  CTC  :  학습',
     size=9.5, color='#3D7A5F', bold=True)

# Arrow
arrow(9.62, PY1, 11.85, PY1, lw=2.0, color='#7B8794')
chip(10.74, PY1 + 0.30, '학습 완료', '#3A5470', size=10)

# Model B (output of step 1)
box(13.50, PY1, 3.20, 1.70, C_GOLD, E_GOLD, lw=1.8)
text(13.50, PY1 + 0.50, 'Model B', size=15, bold=True, color='#7A5A2E')
text(13.50, PY1 + 0.10, '(Base / Teacher 후보)',
     size=10, color='#8C6A3D', italic=True)
text(13.50, PY1 - 0.30,
     'val  PER  ≈  1.32',
     size=11.5, color='#5C7A4F', bold=True)
text(13.50, PY1 - 0.62,
     'best checkpoint',
     size=9, color=C_MUTED, italic=True)

# ══════════════════════════════════════════════════════════════════════════
# BRIDGE  Model B → Teacher
# ══════════════════════════════════════════════════════════════════════════
arrow(13.50, PY1 - 0.90, 13.50, 8.05, lw=2.2,
      color='#B5905A', rad=0.0)
ax.text(13.50, 7.95,
        '↓   Model B 를 그대로 Teacher 로 투입',
        ha='center', va='center', fontsize=13,
        fontweight='bold', color='#7A5A2E',
        bbox=dict(boxstyle='round,pad=0.45',
                  facecolor='#FAF3E6', edgecolor='#C29A6B', lw=1.4),
        zorder=5)

# Section separator
ax.add_patch(Rectangle((0.35, 7.45), W - 0.70, 0.012,
                       facecolor='#D8DEE9', edgecolor='none', zorder=2))

# ══════════════════════════════════════════════════════════════════════════
# STEP ②  MPL : Teacher ↔ Student 상호작용  (y ≈ 2.4 ~ 7.2)
# ══════════════════════════════════════════════════════════════════════════
text(0.5, 7.15,
     '②   MPL 학습  ·  Teacher  ↔  Student  상호작용',
     size=15, bold=True, color=C_SECTION, ha='left')

# ── Layout coords ───────────────────────────────────────────────────────
# Top row : Teacher  →  pseudo-label  →  Student
T_X, T_Y, T_W, T_H = 3.70, 5.30, 3.30, 2.20
P_X, P_Y, P_W, P_H = 9.00, 5.30, 3.10, 1.60
S_X, S_Y, S_W, S_H = 14.30, 5.30, 3.30, 2.20

# Bottom row : data inputs
U_X, U_Y, U_W, U_H = 3.70, 2.95, 3.00, 1.30
L_X, L_Y, L_W, L_H = 14.30, 2.95, 3.00, 1.30

# ── Teacher ─────────────────────────────────────────────────────────────
box(T_X, T_Y, T_W, T_H, C_BLUE, E_BLUE, lw=1.8)
text(T_X, T_Y + 0.78, 'Teacher', size=16, bold=True, color='#3F6396')
text(T_X, T_Y + 0.38, '(=  Model B  ↑)', size=11,
     color='#5A7BA8', italic=True)
text(T_X, T_Y + 0.02, 'CTC greedy decode',
     size=10, color=C_SUB)
text(T_X, T_Y - 0.30, '+  per-frame confidence',
     size=10, color=C_SUB)
text(T_X, T_Y - 0.70, 'inference mode',
     size=9.5, color=C_MUTED, italic=True)

# ── Pseudo-label (middle) ───────────────────────────────────────────────
box(P_X, P_Y, P_W, P_H, C_PURPLE, E_PURPLE)
text(P_X, P_Y + 0.42, 'pseudo-label', size=13.5, bold=True, color='#604D86')
text(P_X, P_Y - 0.02,
     'confidence  ≥  -0.3',
     size=10.5, color=C_TEXT)
text(P_X, P_Y - 0.42,
     '통과한 utterance 만 채택',
     size=9.5, color=C_MUTED, italic=True)

# ── Student ─────────────────────────────────────────────────────────────
box(S_X, S_Y, S_W, S_H, C_MINT, E_MINT, lw=1.8)
text(S_X, S_Y + 0.78, 'Student', size=16, bold=True, color='#3D7A5F')
text(S_X, S_Y + 0.38, '(MPL Round 1 학습 중)', size=11,
     color='#4F8A6F', italic=True)
text(S_X, S_Y + 0.02, 'wav2vec 2.0  fine-tune',
     size=10, color=C_SUB)
text(S_X, S_Y - 0.30, 'CTC loss  (mean)',
     size=10, color=C_SUB)
text(S_X, S_Y - 0.70, 'CNN+하위6 frozen  ·  상위6+CTC 학습',
     size=8.8, color=C_MUTED)

# ── Inputs : Unlabeled / Labeled ×5 ─────────────────────────────────────
box(U_X, U_Y, U_W, U_H, C_PINK, E_PINK)
text(U_X, U_Y + 0.32, 'Unlabeled', size=13.5, bold=True, color='#9A5C5C')
text(U_X, U_Y - 0.10, 'AIHub  L2 wav', size=10, color=C_SUB)
text(U_X, U_Y - 0.42, '91,594  wav', size=11, bold=True, color=C_TEXT)

box(L_X, L_Y, L_W, L_H, C_BEIGE, E_BEIGE)
text(L_X, L_Y + 0.32, 'Labeled', size=13.5, bold=True, color='#8C6A3D')
text(L_X, L_Y - 0.10, '×  5  repeat', size=11, color=C_TEXT, bold=True)
text(L_X, L_Y - 0.42, '2,600  →  oversample', size=9.5,
     color=C_MUTED, italic=True)

# ══════════════════════════════════════════════════════════════════════════
# Arrows showing Teacher ↔ Student interaction
# ══════════════════════════════════════════════════════════════════════════
# Unlabeled → Teacher
arrow(U_X, U_Y + U_H/2, T_X, T_Y - T_H/2, lw=1.7, color='#9A5C5C')
chip(U_X - 0.95, (T_Y - T_H/2 + U_Y + U_H/2)/2 + 0.05,
     '추론\n입력', '#9A5C5C', size=9)

# Teacher → pseudo-label  (forward)
arrow(T_X + T_W/2, T_Y + 0.20, P_X - P_W/2, P_Y + 0.20,
      lw=2.0, color='#5A7BA8')
chip((T_X + T_W/2 + P_X - P_W/2)/2, T_Y + 0.70,
     'pseudo-label\n+ confidence', '#3F6396', size=9.5)

# pseudo-label → Student (supervision)
arrow(P_X + P_W/2, P_Y + 0.20, S_X - S_W/2, S_Y + 0.20,
      lw=2.0, color='#7A6BA0')
chip((P_X + P_W/2 + S_X - S_W/2)/2, P_Y + 0.70,
     'supervision', '#604D86', size=9.5)

# Labeled ×5 → Student
arrow(L_X, L_Y + L_H/2, S_X, S_Y - S_H/2, lw=1.7, color='#8C6A3D')
chip(L_X + 0.95, (L_Y + L_H/2 + S_Y - S_H/2)/2 + 0.05,
     '직접\n학습', '#8C6A3D', size=9)

# ⟵  EMA(0.999) : Student → Teacher  (the key backward interaction)
ax.add_patch(FancyArrowPatch(
    (S_X - S_W/2 + 0.30, S_Y - 0.55),
    (T_X + T_W/2 - 0.30, T_Y - 0.55),
    arrowstyle='-|>', mutation_scale=22,
    color='#805AD5', linewidth=2.2,
    connectionstyle='arc3,rad=0.32',
    linestyle=(0, (5, 3)), zorder=6))
ax.text((T_X + S_X) / 2, 2.10,
        '④   EMA ( momentum 0.999 )  로  Student → Teacher  weight 점진 업데이트',
        ha='center', va='center', fontsize=12, fontweight='bold',
        color='#553C9A', style='italic',
        bbox=dict(boxstyle='round,pad=0.45',
                  facecolor='#F5F0FA', edgecolor='#9686B5', lw=1.3),
        zorder=7)

# Dashed enclosing the entire MPL interaction
ax.add_patch(FancyBboxPatch(
    (1.70, 1.65), 14.60, 5.20,
    boxstyle="round,pad=0.04,rounding_size=0.25",
    linewidth=1, edgecolor='#C8D0DB', facecolor='none',
    linestyle=(0, (5, 4)), zorder=1))

# Section separator
ax.add_patch(Rectangle((0.35, 1.40), W - 0.70, 0.012,
                       facecolor='#D8DEE9', edgecolor='none', zorder=2))

# ══════════════════════════════════════════════════════════════════════════
# STEP ③  결과
# ══════════════════════════════════════════════════════════════════════════
text(0.5, 1.05,
     '③   결과  ·  MPL Round 1',
     size=15, bold=True, color=C_SECTION, ha='left')

# Result bar
box(W/2, 0.55, 14.0, 0.85, C_BEIGE, E_BEIGE, lw=1.8)
text(W/2 - 4.8, 0.55, 'MPL Round 1', size=14, bold=True, color='#7A5A2E',
     ha='left')
text(W/2 - 1.0, 0.55, 'PER  17 %', size=14, bold=True, color='#3D7A5F',
     ha='left')
text(W/2 + 1.6, 0.55, '·', size=14, color=C_MUTED, ha='left')
text(W/2 + 1.9, 0.55, 'F1  68 %', size=14, bold=True, color='#3D7A5F',
     ha='left')
text(W/2 + 5.0, 0.55, '(unseen AIHub eval)',
     size=10, color=C_MUTED, italic=True, ha='left')

plt.tight_layout(pad=0.2)
out = '/Users/junhuckjung/Desktop/clazy/MPL_Round1_PPT_v4.png'
plt.savefig(out, dpi=200, bbox_inches='tight', facecolor='white')
print(f'Saved: {out}')
