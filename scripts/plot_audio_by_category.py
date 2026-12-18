"""Figure: mean per-tag ROC-AUC by category for lyrics, MFCC audio and lyrics+VGGish fusion (validation).
Usage: python scripts/plot_audio_by_category.py results/Harish paper/figs/audio_by_category.pdf"""
import sys, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = sys.argv[1]
mf = pd.read_csv(f"{R}/audio/audio_mfcc_lr_tuned_on_val_per_category.csv").set_index("category")
g = pd.read_csv(f"{R}/audio_fusion/category_gains_val.csv").set_index("category")
cats = ["genre","instrumentation/production","era","mood/emotion","theme","other"]
lab = ["Genre (71)","Instr./prod. (7)","Era (10)","Mood (13)","Theme (4)","Other (7)"]
series = [("Lyrics (TF-IDF + style)", g.loc[cats,"lyrics_ROC-AUC"], "#257de0"),
          ("Audio (MFCC)", mf.loc[cats,"ROC-AUC"], "#f47230"),
          ("Lyrics + VGGish fusion", g.loc[cats,"fusion_ROC-AUC"], "#00b894")]
plt.rcParams.update({"font.size":7.5,"font.family":"serif"})
fig, ax = plt.subplots(figsize=(3.4,2.6))
w=0.26
for i,(n,v,c) in enumerate(series):
    x=[j+(i-1)*w for j in range(len(cats))]
    ax.bar(x, v.values-0.5, w-0.03, bottom=0.5, color=c, label=n, edgecolor="white", linewidth=0.6)
ax.set_xticks(range(len(cats))); ax.set_xticklabels(lab, rotation=25, ha="right")
ax.set_ylim(0.5,0.9); ax.set_ylabel("Mean per-tag ROC-AUC")
ax.axhline(0.5,color="#666666",lw=0.6)
for s in ("top","right"): ax.spines[s].set_visible(False)
ax.spines["left"].set_color("#666666"); ax.spines["bottom"].set_visible(False)
ax.tick_params(colors="#191919", length=2)
ax.yaxis.grid(True,color="#e6e6e6",lw=0.5); ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=6.5, loc="lower center", bbox_to_anchor=(0.5,1.0), ncol=2, columnspacing=1, handlelength=1.2)
fig.tight_layout(pad=0.3)
fig.savefig(sys.argv[2]); fig.savefig(sys.argv[2].replace(".pdf",".png"), dpi=200)
