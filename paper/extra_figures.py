"""Per-label AUROC and referral figures for the paper, from the saved analysis tables in v2.1/analysis/."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BLUE, YELLOW, GREEN, RED = "#1F4E9C", "#E3A800", "#5FA65A", "#C8102E"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "pdf.fonttype": 42})

a = pd.read_csv("v2.1/analysis/per_class_auroc.csv")
cols = {"DenseNet121 seed 42 (V2)": ("DenseNet121 seed 42", BLUE, "o"), "DenseNet121 seed 1": ("DenseNet121 seed 1", GREEN, "s"),
        "DenseNet121 seed 2": ("DenseNet121 seed 2", YELLOW, "D"), "EfficientNet-B0": ("EfficientNet-B0 seed 42", RED, "^")}
a["mean"] = a[list(cols)].mean(axis=1); a = a.sort_values("mean")
fig, ax = plt.subplots(figsize=(5.6, 4.0))
y = range(len(a))
for c, (lab, col, m) in cols.items():
    ax.scatter(a[c], y, s=22, color=col, marker=m, label=lab, zorder=3)
ax.set_yticks(list(y)); ax.set_yticklabels(a.label.str.replace("_", " "))
ax.set_xlabel("Test AUROC"); ax.grid(axis="x", color="#e5e5e5"); ax.set_xlim(0.66, 0.95)
ax.legend(frameon=False, loc="lower right", fontsize=8)
fig.tight_layout(); fig.savefig("paper/figures/per_label_auroc.pdf"); plt.close(fig)

r = pd.read_csv("v2.1/analysis/referral.csv")
fig, ax = plt.subplots(figsize=(4.6, 3.2))
for run, lab, col in [("densenet121_seed2", "DenseNet121 seed 2", BLUE), ("efficientnet_b0_seed42", "EfficientNet-B0", RED)]:
    for p, ls in [("raw", "-"), ("calibrated", "--")]:
        d = r[(r.run == run) & (r.probabilities == p)].sort_values("coverage", ascending=False)
        ax.plot(d.coverage * 100, d.mean_auroc_kept, ls, color=col, marker="o", ms=3.5, label=f"{lab}, {p}")
ax.invert_xaxis(); ax.set_xlabel("Images kept by the model (%)"); ax.set_ylabel("Mean AUROC on kept images")
ax.grid(color="#e5e5e5"); ax.legend(frameon=False, fontsize=7.5)
fig.tight_layout(); fig.savefig("paper/figures/referral.pdf"); plt.close(fig)
