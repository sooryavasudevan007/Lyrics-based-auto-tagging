"""Figure: test ROC-AUC by tag category for TF-IDF LR (C=3), frozen MiniLM, fine-tuned MiniLM and their fusion.
Usage: python scripts/plot_test_by_category.py results/test/per_category_test.csv paper/figs/test_by_category.pdf"""
import sys, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
d = pd.read_csv(sys.argv[1])
cats = ["genre", "theme", "instrumentation/production", "era", "mood/emotion", "other"]
lab = ["Genre (71)", "Theme (4)", "Instr./prod. (7)", "Era (10)", "Mood (13)", "Other (7)"]
series = [("TF-IDF + LR ($C$=3)", "tfidf_lr_c3", "#257de0"), ("Frozen MiniLM", "minilm", "#f47230"),
          ("Fine-tuned MiniLM", "minilm_ft", "#00b894"), ("Fusion FT", "fusion_ft", "#7b5cd6")]
plt.rcParams.update({"font.size": 7.5, "font.family": "serif"})
fig, ax = plt.subplots(figsize=(3.4, 2.5)); w = 0.2
for i, (n, m, c) in enumerate(series):
    v = d[d.model == m].set_index("category").loc[cats, "ROC-AUC"]
    ax.bar([j + (i - 1.5) * w for j in range(len(cats))], v.values - 0.5, w - 0.03, bottom=0.5,
           color=c, label=n, edgecolor="white", linewidth=0.6)
ax.set_xticks(range(len(cats))); ax.set_xticklabels(lab, rotation=25, ha="right")
ax.set_ylim(0.5, 0.9); ax.set_ylabel("Mean per-tag ROC-AUC (test)")
for s in ("top", "right", "bottom"): ax.spines[s].set_visible(False)
ax.spines["left"].set_color("#666666"); ax.axhline(0.5, color="#666666", lw=0.6)
ax.tick_params(colors="#191919", length=2); ax.yaxis.grid(True, color="#e6e6e6", lw=0.5); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, columnspacing=1, handlelength=1.2)
fig.tight_layout(pad=0.3); fig.savefig(sys.argv[2])
if len(sys.argv) > 3: fig.savefig(sys.argv[3], dpi=200)
