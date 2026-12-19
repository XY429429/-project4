"""Draw the two vector figures used by the Project 4 report.

The figures are generated from code so every colour and label can be traced
back to the implementation:

    red   = implemented by the student (TODO-01 ... TODO-09)
    grey  = provided by the course package
    blue  = tensor / activation / result

Outputs (written next to this file):
    architecture.pdf / architecture.png   full CLIP dual-tower overview
    results.pdf      / results.png        10 x 10 similarity + Top-1 margins

Run with any Python that has matplotlib and NumPy, e.g.

    python make_figure.py
"""
from pathlib import Path
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.path import Path as MplPath

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 7,
        "axes.linewidth": 0,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }
)

C = {
    "student": {"fc": "#FDEDEC", "ec": "#C0392B", "tc": "#7B241C"},
    "given": {"fc": "#F4F6F7", "ec": "#7F8C8D", "tc": "#2C3E50"},
    "tensor": {"fc": "#EAF2F8", "ec": "#2471A3", "tc": "#1B4F72"},
}
ARROW = "#566573"
RED = "#C0392B"
INK = "#17202A"


def make_architecture():
    # Canvas width 17.4 cm; the y axis is shifted so the drawing fits 17.9 cm.
    W, H = 17.4, 17.9
    fig = plt.figure(figsize=(W / 2.54, H / 2.54), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0.9, 18.8)
    ax.axis("off")
    ax.set_aspect("equal")

    def box(x, y, w, h, text, kind, fs=5.9, lw=0.85, z=3, ls="-"):
        c = C[kind]
        ax.add_patch(
            FancyBboxPatch(
                (x - w / 2, y - h / 2), w, h,
                boxstyle="round,pad=0.02,rounding_size=0.10",
                linewidth=lw, edgecolor=c["ec"], facecolor=c["fc"],
                zorder=z, linestyle=ls,
            )
        )
        ax.text(x, y, text, ha="center", va="center", fontsize=fs,
                color=c["tc"], zorder=z + 1, linespacing=1.2)

    def arrow(p0, p1, color=ARROW, lw=0.9, ms=6.0, ls="-", z=2):
        ax.add_patch(
            FancyArrowPatch(
                p0, p1, arrowstyle="-|>", mutation_scale=ms, linewidth=lw,
                color=color, zorder=z, linestyle=ls, shrinkA=0.5, shrinkB=0.5,
            )
        )

    def elbow(points, color=ARROW, lw=0.9, ms=6.0, ls="-", z=2):
        codes = [MplPath.MOVETO] + [MplPath.LINETO] * (len(points) - 1)
        ax.add_patch(
            FancyArrowPatch(
                path=MplPath(points, codes), arrowstyle="-|>", mutation_scale=ms,
                linewidth=lw, color=color, zorder=z, linestyle=ls,
            )
        )

    def container(x0, y0, x1, y1, label):
        ax.add_patch(
            FancyBboxPatch(
                (x0, y0), x1 - x0, y1 - y0,
                boxstyle="round,pad=0.02,rounding_size=0.13",
                linewidth=0.9, edgecolor=RED, facecolor="#FFF9F8",
                linestyle=(0, (4, 2)), zorder=1,
            )
        )
        ax.text(x0 + 0.14, y1 - 0.10, label, ha="left", va="top", fontsize=5.8,
                color=RED, style="italic", zorder=2)

    def plus(x, y, r=0.17):
        ax.add_patch(Circle((x, y), r, facecolor="white", edgecolor=RED,
                            linewidth=0.9, zorder=4))
        ax.text(x, y - 0.01, "+", ha="center", va="center", fontsize=8.5,
                color=RED, fontweight="bold", zorder=5)

    def tag(x, y, text, color=RED, fs=5.6, rot=0, ha="left", va="center"):
        ax.text(x, y, text, ha=ha, va=va, fontsize=fs, color=color, rotation=rot,
                zorder=6,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.92))

    def badge(x, y, w, h, text):
        ax.add_patch(
            FancyBboxPatch(
                (x - w / 2, y - h / 2), w, h,
                boxstyle="round,pad=0.02,rounding_size=0.09",
                linewidth=0.7, edgecolor=RED, facecolor="#FDEDEC", zorder=3,
            )
        )
        ax.text(x, y, text, ha="center", va="center", fontsize=5.8, color=RED, zorder=4)

    # ======================================================================
    # (a) Dual-tower pipeline: two vertical columns, 7 boxes each.
    # ======================================================================
    ax.text(0.4, 18.62, "(a) Dual-tower OpenCLIP ViT-B/32:  image tower (left)  ·  text tower (right)",
            fontsize=9.2, fontweight="bold", color=INK)
    ax.text(4.35, 18.18, "Image tower  ·  12 layers,  width 768,  12 heads", ha="center",
            va="center", fontsize=6.6, color="#1B4F72", fontweight="bold")
    ax.text(13.05, 18.18, "Text tower  ·  12 layers,  width 512,  8 heads,  causal", ha="center",
            va="center", fontsize=6.6, color="#1B4F72", fontweight="bold")

    cx_l, cx_r, bw, bh = 4.35, 13.05, 7.75, 0.70
    ys = [17.52, 16.60, 15.68, 14.76, 13.84, 12.92, 12.00]

    left = [
        ("given",
         "PreprocessImage (given)\nresize shortest edge 224 · center crop · /255 · mean/std  →  [B, 3, 224, 224]"),
        ("student",
         "TODO-01  Patchify\n[B, 3, 224, 224]  →  reshape 7×32 | 7×32  →  transpose  →  [B, 49, 3072]"),
        ("student",
         "TODO-05  Embed\npatch linear 3072→768 (no bias)  +  CLS  +  pos[50, 768]  →  [B, 50, 768]"),
        ("given",
         "LayerNorm pre (given)  ·  [B, 50, 768]"),
        ("student",
         "TODO-02 / 03 / 04  Transformer block × 12\nH = 12 heads,  d = 64,  causal = False (all 50 tokens visible)"),
        ("student",
         "TODO-06  Pool CLS · post-LN · project\nx[:, 0] → [B, 768]  →  ln_post  →  visual.proj [768, 512]  →  L2 normalize"),
        ("tensor",
         "Image feature  I  [B, 512]   (unit length,  ‖I‖₂ = 1)"),
    ]
    right = [
        ("given",
         "PreprocessText (given)\nclean · tokenize · byte-level BPE · SOT / EOT · pad  →  tokens [B, 77]"),
        ("given",
         "Embedding (given)\ntoken_embedding[tokens]  +  positional_embedding[77, 512]  →  [B, 77, 512]"),
        ("student",
         "TODO-07  Transformer block × 12\nH = 8 heads,  d = 64,  causal mask (given): query i sees keys 0…i only"),
        ("given",
         "ln_final (given)  ·  [B, 77, 512]"),
        ("student",
         "TODO-07  EOT pooling + projection\nfirst EOT = 49407 position → [B, 512]  →  text_projection [512, 512]"),
        ("student",
         "TODO-07  L2 normalize\nunit-length text vector  →  [B, 512]"),
        ("tensor",
         "Text feature  T  [B, 512]   (unit length,  ‖T‖₂ = 1)"),
    ]
    for cx, items in ((cx_l, left), (cx_r, right)):
        for y, (kind, text) in zip(ys, items):
            box(cx, y, bw, bh, text, kind, fs=5.5 if "\n" in text else 5.8)
        for y0, y1 in zip(ys[:-1], ys[1:]):
            arrow((cx, y0 - bh / 2), (cx, y1 + bh / 2), ms=5.2)

    # ======================================================================
    # (b) Inside one Transformer block (bottom-left).
    # ======================================================================
    ax.plot([0.4, 17.0], [11.15, 11.15], color="#D5D8DC", linewidth=0.6, zorder=1)
    ax.text(0.4, 10.76, "(b) Inside one Transformer block (×12)",
            fontsize=9.0, fontweight="bold", color=INK)

    bx = 4.40
    box(bx, 10.18, 3.40, 0.58, "x  [B, L, D]   (L = 50 or 77)", "tensor", fs=5.8)
    arrow((bx, 9.89), (bx, 9.63), ms=5.2)
    box(bx, 9.36, 3.40, 0.52, "LayerNorm 1  (given)", "given", fs=5.8)
    arrow((bx, 9.10), (bx, 8.94), ms=5.2)

    container(0.45, 7.20, 8.35, 8.90, "Multi-Head Self-Attention   (H heads, d = 64)")
    att_y, att_h = 7.72, 0.98
    att = [
        (1.36, 1.62, "TODO-03  QKV proj\nx·W_qkvᵀ + b\n→ [B, L, 3D]"),
        (3.27, 1.86, "TODO-02 / 03  heads\nreshape H×64 · QKᵀ/√64\n→ [B, H, L, L]"),
        (5.30, 1.86, "causal mask (given)\nTODO-03  softmax\nmax · exp · /sum"),
        (7.33, 1.86, "TODO-03  context\nP·V → merge H\nout_proj → [B, L, D]"),
    ]
    for cx, w, text in att:
        box(cx, att_y, w, att_h, text, "student", fs=4.85)
    for (a, wa, _), (b, wb, _) in zip(att[:-1], att[1:]):
        arrow((a + wa / 2, att_y), (b - wb / 2, att_y), ms=4.4)

    arrow((bx, 7.20), (bx, 6.84), ms=5.2)
    plus(bx, 6.64)
    elbow([(bx - 1.70, 10.18), (0.16, 10.18), (0.16, 6.64), (bx - 0.19, 6.64)], ms=5.6)
    tag(1.15, 6.90, "TODO-04  residual +")

    arrow((bx, 6.45), (bx, 6.20), ms=5.2)
    box(bx, 5.94, 3.40, 0.52, "LayerNorm 2  (given)", "given", fs=5.8)
    arrow((bx, 5.68), (bx, 5.50), ms=5.2)

    container(2.30, 3.92, 6.50, 5.44, "MLP  (feed-forward)")
    mlp_y, mlp_h = 4.40, 0.82
    box(3.12, mlp_y, 1.42, mlp_h, "TODO-04\nLinear D → 4D", "student", fs=5.3)
    box(4.40, mlp_y, 1.08, mlp_h, "GELU\n(given)", "given", fs=5.3)
    box(5.68, mlp_y, 1.42, mlp_h, "TODO-04\nLinear 4D → D", "student", fs=5.3)
    arrow((3.83, mlp_y), (3.86, mlp_y), ms=4.4)
    arrow((4.94, mlp_y), (4.97, mlp_y), ms=4.4)

    arrow((bx, 3.92), (bx, 3.48), ms=5.2)
    plus(bx, 3.28)
    elbow([(bx + 0.19, 6.64), (6.92, 6.64), (6.92, 3.28), (bx + 0.19, 3.28)], ms=5.6)
    tag(7.02, 4.95, "TODO-04  residual +", rot=90)

    arrow((bx, 3.09), (bx, 2.84), ms=5.2)
    box(bx, 2.56, 3.40, 0.55, "x_out  [B, L, D]", "tensor", fs=5.8)
    badge(7.28, 10.18, 1.92, 0.40, "repeated × 12")

    # ======================================================================
    # (c) Shared space: similarity, ranking, symmetric loss (bottom-right).
    # ======================================================================
    ax.plot([8.72, 8.72], [2.20, 10.70], color="#D5D8DC", linewidth=0.6, zorder=1)
    ax.text(8.95, 10.76, "(c) Shared space: similarity, ranking, loss",
            fontsize=9.0, fontweight="bold", color=INK)

    box(10.72, 10.18, 3.30, 0.58, "Image feature  I  [N, 512]", "tensor", fs=5.8)
    box(14.75, 10.18, 3.30, 0.58, "Text feature  T  [M, 512]", "tensor", fs=5.8)

    box(12.75, 9.02, 6.90, 0.74,
        "TODO-08  similarity    S = I · Tᵀ\nunit vectors ⇒ cosine similarity,   S ∈ [N, M]",
        "student", fs=5.7)
    elbow([(10.72, 9.89), (10.72, 9.48), (12.55, 9.48), (12.55, 9.39)], ms=5.0)
    elbow([(14.75, 9.89), (14.75, 9.48), (12.95, 9.48), (12.95, 9.39)], ms=5.0)

    # left branch: contrastive loss
    arrow((11.30, 8.65), (11.30, 8.30), ms=5.0)
    box(11.30, 7.22, 4.52, 2.02,
        "TODO-09  symmetric contrastive loss\n"
        "logits = S · exp(logit_scale)      (scale = 100)\n"
        "for logits and logitsᵀ (both directions):\n"
        "max-shift → exp → sum → log − shifted[i,i]\n"
        "L = ½ (mean rows + mean rows of logitsᵀ)",
        "student", fs=5.05)
    arrow((11.30, 6.21), (11.30, 5.82), ms=5.0)
    box(11.30, 5.52, 3.90, 0.52, "symmetric loss  L  (Python float)", "tensor", fs=5.7)

    # right branch: ranking
    arrow((14.85, 8.65), (14.85, 8.30), ms=5.0)
    box(15.00, 7.22, 2.50, 1.15, "rank()  (given)\nstable sort by −score\n→ Top-K indices", "given", fs=5.5)
    arrow((15.00, 6.645), (15.00, 5.82), ms=5.0)
    box(15.00, 5.52, 2.50, 0.52, "Top-K matches", "tensor", fs=5.7)

    ax.text(12.75, 4.75,
            "Text → image:  rank each column of S        Image → text:  rank each row of S",
            ha="center", va="center", fontsize=5.5, color="#566573", zorder=3)
    ax.text(12.75, 4.33,
            "logit_scale is the learned inverse temperature;  every dot product is computed in float32.",
            ha="center", va="center", fontsize=5.5, color="#566573", zorder=3)

    # ======================================================================
    # Legend strip.
    # ======================================================================
    ax.add_patch(
        FancyBboxPatch(
            (0.50, 1.00), 16.20, 1.16,
            boxstyle="round,pad=0.02,rounding_size=0.10",
            linewidth=0.6, edgecolor="#D5D8DC", facecolor="#FCFCFC", zorder=1,
        )
    )
    ax.text(0.62, 1.90, "Legend", fontsize=6.6, fontweight="bold", color=INK, va="center")

    def legend_item(x, kind, text):
        c = C[kind]
        ax.add_patch(
            FancyBboxPatch(
                (x, 1.75), 0.46, 0.30,
                boxstyle="round,pad=0.01,rounding_size=0.05",
                linewidth=0.7, edgecolor=c["ec"], facecolor=c["fc"], zorder=3,
            )
        )
        ax.text(x + 0.56, 1.90, text, ha="left", va="center", fontsize=5.7, color="#2C3E50")

    legend_item(1.62, "student", "implemented in this project (TODO-01…09)")
    legend_item(7.25, "given", "provided by the course package")
    legend_item(11.40, "tensor", "tensor / activation / result")
    ax.text(0.70, 1.36,
            "All arrays are float32 (151,277,313 parameters in openclip.npz).  In each block only the causal-mask lines, LayerNorm and GELU are course-provided.",
            fontsize=5.3, color="#566573", va="center")

    fig.savefig(HERE / "architecture.pdf")
    fig.savefig(HERE / "architecture.png", dpi=300)
    plt.close(fig)
    print("wrote", HERE / "architecture.pdf")


def make_results():
    S = np.load(RESULTS / "demo_similarity.npy")
    n = S.shape[0]
    idx = np.arange(n)

    fig = plt.figure(figsize=(17.0 / 2.54, 6.9 / 2.54), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 1.0], wspace=0.22,
                          left=0.07, right=0.985, top=0.88, bottom=0.215)

    # ---- (a) similarity heatmap ------------------------------------------
    ax1 = fig.add_subplot(gs[0, 0])
    im = ax1.imshow(S, cmap="YlGnBu", vmin=0.40, vmax=0.85)
    for i in range(n):
        for j in range(n):
            ax1.text(j, i, f"{S[i, j]:.2f}", ha="center", va="center", fontsize=5.0,
                     color="white" if S[i, j] > 0.70 else "#1B2631")
        ax1.add_patch(Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False,
                                edgecolor="#C0392B", linewidth=1.3, zorder=5))
    ax1.set_xticks(idx, [f"T{i + 1}" for i in idx], fontsize=5.6)
    ax1.set_yticks(idx, [f"I{i + 1}" for i in idx], fontsize=5.6)
    ax1.tick_params(length=0, pad=1.5)
    for lab in ax1.get_xticklabels():
        lab.set_color("#C0392B")
    for lab in ax1.get_yticklabels():
        lab.set_color("#C0392B")
    for spine in ax1.spines.values():
        spine.set_visible(False)
    ax1.set_title("(a)  Image–text cosine similarity  S = I·Tᵀ", fontsize=7.4,
                  fontweight="bold", pad=5)
    cb = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.025)
    cb.ax.tick_params(labelsize=5.4, length=2, pad=1)
    cb.outline.set_linewidth(0.4)

    # ---- (b) diagonal vs best wrong candidate ----------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    diag = np.diag(S)
    best_wrong = np.array([max(np.delete(S[i], i).max(), np.delete(S[:, i], i).max())
                           for i in range(n)])
    y = np.arange(n)
    ax2.barh(y - 0.19, diag, height=0.36, color="#C0392B", edgecolor="none",
             label="matching pair  S[i, i]")
    ax2.barh(y + 0.19, best_wrong, height=0.36, color="#AEB6BF", edgecolor="none",
             label="best wrong candidate")
    for i in range(n):
        ax2.text(diag[i] + 0.008, i - 0.19, f"{diag[i]:.3f}", va="center",
                 fontsize=5.1, color="#7B241C")
        ax2.text(best_wrong[i] + 0.008, i + 0.19, f"{best_wrong[i]:.3f}", va="center",
                 fontsize=4.9, color="#566573")
        ax2.text(1.03, i, f"+{diag[i] - best_wrong[i]:.3f}", va="center",
                 ha="right", fontsize=5.4, color=INK, fontweight="bold")
    ax2.set_yticks(y, [f"pair {i + 1}" for i in y], fontsize=5.6)
    ax2.set_xlim(0.40, 1.04)
    ax2.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    ax2.set_ylim(n - 0.40, -0.92)
    ax2.tick_params(axis="x", labelsize=5.4, length=2, pad=1)
    ax2.tick_params(axis="y", length=0, pad=2)
    ax2.set_xlabel("cosine similarity", fontsize=5.8, labelpad=1.5)
    ax2.grid(axis="x", color="#E5E8E8", linewidth=0.5, zorder=0)
    ax2.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax2.spines[side].set_visible(False)
    ax2.spines["bottom"].set_color("#95A5A6")
    ax2.spines["bottom"].set_linewidth(0.5)
    ax2.text(1.035, -0.82, "margin", ha="right", va="center", fontsize=5.4,
             color="#566573", style="italic")
    ax2.set_title("(b)  Matching pair vs. best wrong candidate", fontsize=7.4,
                  fontweight="bold", pad=5)
    handles, labels = ax2.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=5.6,
               frameon=False, bbox_to_anchor=(0.725, 0.055), handlelength=1.1,
               columnspacing=1.6, handletextpad=0.4)

    fig.savefig(HERE / "results.pdf")
    fig.savefig(HERE / "results.png", dpi=300)
    plt.close(fig)
    print("wrote", HERE / "results.pdf")


if __name__ == "__main__":
    make_architecture()
    make_results()
