"""Draw source-aligned paper diagrams; no detector inference or training."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = Path(__file__).resolve().parents[1] / "reports/paper_figures_v1"
BLUE, GREEN, ORANGE, GRAY = "#DCEAF5", "#DDEFE9", "#FBE8CF", "#EDF0F3"
INK = "#243746"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                     "svg.fonttype": "none", "pdf.fonttype": 42})


def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set(xlim=(0, w), ylim=(0, h))
    ax.axis("off")
    fig.subplots_adjust(left=.015, right=.985, bottom=.025, top=.975)
    return fig, ax


def box(ax, x, y, w, h, label, color=GRAY, size=10):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.025,rounding_size=0.08",
                               linewidth=1.1, edgecolor=INK, facecolor=color, zorder=3))
    ax.text(x+w/2, y+h/2, label, ha="center", va="center", fontsize=size, color=INK, zorder=4)


def line(ax, points, dashed=False, color=INK):
    for a, b in zip(points[:-2], points[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=1.1,
                linestyle="--" if dashed else "-", zorder=1)
    ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", mutation_scale=10,
                                lw=1.1, linestyle="--" if dashed else "-", color=color, zorder=2))


def note(ax, x, y, text, size=10):
    ax.text(x, y, text, ha="left", va="center", fontsize=size, color=INK)


def save(fig, name):
    for ext in ("svg", "pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, facecolor="white")
    plt.close(fig)


def framework():
    fig, ax = canvas(16, 9)
    note(ax, .2, 8.6, "BACKBONE", 12)
    note(ax, 5.0, 8.6, "TOP-DOWN / BOTTOM-UP NECK", 12)
    note(ax, 12.9, 8.6, "STANDARD DETECT", 12)
    blocks = [(7.4, "Input + Conv stem\n640 → 160"),
              (6.0, "2 · CSP-UDDCA\nP2: 64 × 160 × 160"),
              (4.6, "4 · CSP-UDDCA\nP3: 128 × 80 × 80"),
              (3.2, "6 · C3k2\nP4: 128 × 40 × 40"),
              (1.8, "10 · C2PSA (after SPPF)\nP5: 256 × 20 × 20")]
    for i, (y, text) in enumerate(blocks):
        box(ax, .3, y, 3.25, .85, text, BLUE if i in (1, 2) else GRAY)
        if i:
            prev = blocks[i-1][0]
            line(ax, [(1.925, prev), (1.925, y+.85)])
    note(ax, .35, .95, "Stride-2 Conv between backbone stages", 9)
    box(ax, 4.35, 1.8, 2.35, .85, "11 · Nearest upsample\n256 × 40 × 40")
    line(ax, [(3.55, 2.225), (4.35, 2.225)])
    box(ax, 4.35, 3.2, 2.35, .85, "12 · SRCF\nConcat: 384 × 40 × 40", GREEN)
    line(ax, [(5.525, 2.65), (5.525, 3.2)])
    line(ax, [(3.55, 3.625), (4.35, 3.625)])
    box(ax, 7.25, 3.2, 2.25, .85, "13 · C3k2\n128 × 40 × 40")
    line(ax, [(6.7, 3.625), (7.25, 3.625)])
    box(ax, 7.25, 4.6, 2.25, .85, "14 ↑ + 15 Concat\nwith backbone P3")
    line(ax, [(8.375, 4.05), (8.375, 4.6)])
    line(ax, [(3.55, 5.025), (7.25, 5.025)])
    box(ax, 10.0, 4.6, 2.2, .85, "16 · C3k2\nP3: 64 × 80 × 80")
    line(ax, [(9.5, 5.025), (10, 5.025)])
    box(ax, 10.0, 3.2, 2.2, .85, "17 ↓ + 18 Concat\n19 · C3k2 (P4)")
    line(ax, [(11.1, 4.6), (11.1, 4.05)])
    line(ax, [(9.5, 3.625), (10, 3.625)])
    box(ax, 10.0, 1.8, 2.2, .85, "20 ↓ + 21 Concat\n22 · C3k2 (P5)")
    line(ax, [(11.1, 3.2), (11.1, 2.65)])
    line(ax, [(3.55, 2.0), (3.9, 2.0), (3.9, 1.4), (9.75, 1.4), (9.75, 2.225), (10, 2.225)])
    for y, label in [(4.6, "P3 · stride 8"), (3.2, "P4 · stride 16"), (1.8, "P5 · stride 32")]:
        box(ax, 12.9, y, 2.6, .85, label+"\nOriginal cls / reg", GRAY)
        line(ax, [(12.2, y+.425), (12.9, y+.425)])
    box(ax, 9.8, 6.6, 2.8, .85, "GT + TAL assignment", ORANGE)
    box(ax, 13.0, 6.6, 2.5, .85, "FPS auxiliary loss\nTraining only", ORANGE)
    line(ax, [(12.6, 7.025), (13, 7.025)], True)
    line(ax, [(14.2, 5.45), (14.2, 6.6)], True)
    note(ax, 5.0, 7.9, "Blue: UDDCA   Green: SRCF   Dashed: training-only supervision", 10)
    note(ax, 5.0, .45, "n scale; dimensions shown as C × H × W at 640 input.  ↑ nearest ×2; ↓ Conv stride 2.", 9)
    save(fig, "fig01_framework")


def uddca():
    fig, ax = canvas(16, 9)
    box(ax, .3, 5.5, 1.0, .8, "X", BLUE)
    box(ax, 1.9, 5.5, 1.8, .8, "DualConv")
    box(ax, 4.3, 5.5, 1.8, .8, "DualConv")
    box(ax, 6.7, 5.5, 2.2, .8, "Channel attention\nGAP → FC → FC")
    box(ax, 9.5, 5.5, 1.0, .8, "E", BLUE)
    for a, b in [(1.3, 1.9), (3.7, 4.3), (6.1, 6.7), (8.9, 9.5)]:
        line(ax, [(a, 5.9), (b, 5.9)])
    box(ax, 10.9, 7.0, 3.0, .9, "Spatial gate\nDW3×3 → BN → SiLU\n→ 1×1 → sigmoid", GREEN, 9)
    box(ax, 10.9, 4.0, 3.0, .9, "Channel gate\nGAP → 1×1 → SiLU\n→ 1×1 → sigmoid", GREEN, 9)
    line(ax, [(10, 6.3), (10, 7.45), (10.9, 7.45)])
    line(ax, [(10, 5.5), (10, 4.45), (10.9, 4.45)])
    box(ax, 14.5, 5.5, 1.0, .8, "$G_sG_c$")
    line(ax, [(13.9, 7.45), (15, 7.45), (15, 6.3)])
    line(ax, [(13.9, 4.45), (15, 4.45), (15, 5.5)])
    box(ax, 11.0, 2.5, 4.5, .85, "$Y=X+\gamma(0.5+G_sG_c)\odot E$", BLUE, 13)
    line(ax, [(15.0, 5.5), (15.0, 3.35)])
    line(ax, [(10, 5.5), (10, 2.925), (11, 2.925)])
    line(ax, [(.8, 5.5), (.8, 2.925), (11, 2.925)])
    note(ax, 10.9, 1.85, "Broadcast: spatial [B,1,H,W] × channel [B,C,1,1]", 9)
    note(ax, 10.9, 1.3, "Learnable γ starts at 0.5; not an exact identity initialization.", 9)
    box(ax, 1.0, .6, 8.8, 1.45,
        "DualConv detail:  GConv3×3 → BN → SiLU\n"
        "                                      +\n"
        "                             Conv1×1 → BN → SiLU", GRAY, 10)
    note(ax, .4, 8.55, "UDDCAConv core (inside the CSP wrapper at P2 / P3)", 12)
    note(ax, .4, 7.85, "CSP wrapper: 1×1 → split → UDDCA block(s) → concatenate → 1×1", 10)
    note(ax, .4, 7.35, "Channel attention: GAP → FC → ReLU → FC → sigmoid; multiplicative output", 9)
    save(fig, "fig02_uddca")


def srcf():
    fig, ax = canvas(16, 8)
    box(ax, .4, 5.5, 2.0, .8, "Aligned high H", BLUE)
    box(ax, .4, 2.5, 2.0, .8, "Lateral low L", BLUE)
    for y in (5.5, 2.5):
        box(ax, 3.0, y, 2.7, .8, "Independent projection\n1×1 → BN → SiLU")
        box(ax, 6.3, y, 1.8, .8, "L2 normalize\nchannel axis")
        line(ax, [(2.4, y+.4), (3, y+.4)])
        line(ax, [(5.7, y+.4), (6.3, y+.4)])
    box(ax, 8.6, 4.0, 2.4, .9, "Position-wise cosine\n$S=\sum_c Q_{H,c}Q_{L,c}$", GREEN)
    line(ax, [(8.1, 5.9), (9.8, 5.9), (9.8, 4.9)])
    line(ax, [(8.1, 2.9), (9.8, 2.9), (9.8, 4)])
    box(ax, 11.6, 4.0, 3.6, .9, "Residual modulation\n" + r"$L'=L\odot(1+\alpha S)$", GREEN, 12)
    line(ax, [(11, 4.45), (11.6, 4.45)])
    line(ax, [(1.4, 2.5), (1.4, 1.8), (13.4, 1.8), (13.4, 4)])
    box(ax, 11.6, 6.3, 3.6, .85, "Output = Concat(H, L′)\nChannels: c_high + c_low", BLUE)
    line(ax, [(13.4, 4.9), (13.4, 6.3)])
    line(ax, [(1.4, 6.3), (1.4, 6.725), (11.6, 6.725)])
    note(ax, .4, 7.6, "SRCF: similarity-modulated fusion at the P5 → P4 junction", 12)
    note(ax, .4, .95, "α = 0.5 sigmoid(θ), θ₀ = −1.38629436, α₀ ≈ 0.1; scale factor bounded between 0.5 and 1.5.", 10)
    note(ax, .4, .4, "Nearest upsampling occurs before SRCF. No coordinate offsets, warping, or auxiliary consistency loss.", 9)
    save(fig, "fig03_srcf")


def fps():
    fig, ax = canvas(16, 8.6)
    box(ax, .35, 6.8, 3.2, .9, "Original head outputs\nclass logits + decoded boxes", BLUE)
    box(ax, .35, 4.8, 3.2, .9, "GT boxes + original TAL\nforeground assignment", GRAY)
    box(ax, 4.4, 5.7, 5.1, 1.5,
        "Background candidate mask (all required)\n"
        "Not TAL foreground; max class score ≥ 0.25\n"
        "Max IoU to any GT < 0.10\n"
        "Anchor outside all 1.5× GT protection boxes", GREEN, 10)
    line(ax, [(3.55, 7.25), (3.95, 7.25), (3.95, 6.7), (4.4, 6.7)])
    line(ax, [(3.55, 5.25), (3.95, 5.25), (3.95, 6.1), (4.4, 6.1)])
    box(ax, 10.3, 5.7, 5.1, 1.5,
        "Detached discrete selection\n"
        "Per image / level: top-8 per predicted class\n"
        "Then at most 32 per level\n"
        "Choose one class logit per selected anchor", GREEN, 10)
    line(ax, [(9.5, 6.45), (10.3, 6.45)])
    box(ax, 10.3, 3.2, 5.1, 1.1,
        "FPS-v2 margin loss\n"
        r"$L_{FPS}=\operatorname{mean}_{j\in\mathcal{S}}\{[\max(\sigma(z_{j,\hat c_j})-0.25,0)]^2\}$",
        ORANGE, 11)
    line(ax, [(12.85, 5.7), (12.85, 4.3)])
    line(ax, [(1.95, 6.8), (1.95, 3.75), (10.3, 3.75)])
    note(ax, 2.3, 4.05, "Selected logits retain gradients", 9)
    box(ax, 4.4, 1.1, 11.0, 1.15,
        r"$L=7.5L_{box}+0.5[L_{cls}+0.1w(e)L_{FPS}]+1.5L_{DFL}$"
        "\nOriginal detector losses, TAL, decoding and NMS are unchanged", ORANGE, 13)
    line(ax, [(12.85, 3.2), (12.85, 2.25)])
    note(ax, .35, 8.1, "FPS: training-only selective background suppression (v2 rule illustration)", 12)
    note(ax, .35, .45, "w(e): ramp from epoch 10 to 30. Historical exp126/151 settings; variant not stored in checkpoint YAML.", 9)
    save(fig, "fig04_fps_training")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for draw in (framework, uddca, srcf, fps):
        draw()
    print(f"Saved four figures as SVG / PDF / PNG in {OUT}")
