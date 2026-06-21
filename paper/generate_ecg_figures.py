"""Generate ECG-specific figures for research paper."""
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import wfdb
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)

ecg = pd.read_csv(Path(__file__).parent.parent / "archive (8)" / "ecg_biopotential_features.csv")
stroke = pd.read_csv(Path(__file__).parent.parent / "archive (7)" / "healthcare-dataset-stroke-data-ecg.csv")


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


# Fig 19: ECG waveform
record = wfdb.rdrecord("100", pn_dir="mitdb/1.0.0/")
sig = record.p_signal[:3600, 0]
t = np.arange(len(sig)) / record.fs
fig, ax = plt.subplots(figsize=(8, 2.5))
ax.plot(t, sig, color="#2E86AB", lw=0.7)
ax.set_xlabel("Time (s)")
ax.set_ylabel("Amplitude (mV)")
ax.set_title("Sample ECG Biopotential Signal (MIT-BIH Record 100)")
save(fig, "fig19_ecg_waveform")

# Fig 20: RR vs HR scatter
r, _ = stats.pearsonr(ecg["rr_interval_ms"], ecg["heart_rate_bpm"])
fig, ax = plt.subplots(figsize=(5, 4))
colors = ecg["rhythm_label"].map({"Normal": "#4C72B0", "Arrhythmia": "#C44E52"})
ax.scatter(ecg["rr_interval_ms"], ecg["heart_rate_bpm"], c=colors, alpha=0.15, s=8)
ax.set_xlabel("R-R Interval (ms)")
ax.set_ylabel("Heart Rate (bpm)")
ax.set_title(f"ECG Correlation: R-R Interval vs HR (r = {r:.3f})")
save(fig, "fig20_ecg_rr_hr")

# Fig 21: ECG rhythm boxplot
fig, ax = plt.subplots(figsize=(5, 4))
sns.boxplot(data=ecg, x="rhythm_label", y="qrs_duration_ms", hue="rhythm_label",
            palette={"Normal": "#4C72B0", "Arrhythmia": "#C44E52"}, ax=ax, legend=False)
ax.set_title("QRS Duration by Rhythm Class")
ax.set_xlabel("")
save(fig, "fig21_ecg_qrs_boxplot")

# Fig 22: ECG ROC
X = ecg[["heart_rate_bpm", "rr_interval_ms", "qrs_duration_ms", "hrv_sdnn_ms"]]
y = (ecg["rhythm_label"] == "Arrhythmia").astype(int)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
model = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))])
model.fit(Xtr, ytr)
prob = model.predict_proba(Xte)[:, 1]
fpr, tpr, _ = roc_curve(yte, prob)
auc = roc_auc_score(yte, prob)
fig, ax = plt.subplots(figsize=(4.5, 4))
ax.plot(fpr, tpr, lw=2, color="#16A085", label=f"AUC = {auc:.3f}")
ax.plot([0, 1], [0, 1], "k--")
ax.set_xlabel("FPR")
ax.set_ylabel("TPR")
ax.set_title("ECG Rhythm Classifier ROC")
ax.legend()
save(fig, "fig22_ecg_roc")

# Fig 23: Stroke by ECG risk
rates = stroke.groupby("ecg_rhythm_risk")["stroke"].mean() * 100
fig, ax = plt.subplots(figsize=(5, 4))
ax.bar(rates.index.astype(str), rates.values, color="mediumpurple")
ax.set_xlabel("ECG Rhythm Risk Score")
ax.set_ylabel("Stroke Rate (%)")
ax.set_title("Stroke Rate by ECG Rhythm Risk Score")
for i, v in enumerate(rates.values):
    ax.text(i, v + 0.2, f"{v:.1f}%", ha="center")
save(fig, "fig23_stroke_ecg_risk")

# Fig 24: Biopotential pipeline
fig, ax = plt.subplots(figsize=(8, 2.2))
ax.set_xlim(0, 10)
ax.set_ylim(0, 2)
ax.axis("off")
steps = [(0.3, "ECG\nSignal", "#D5E8D4"), (2.2, "R-R / QRS\nExtraction", "#DAE8FC"),
         (4.1, "HR, HRV\nFeatures", "#FFF2CC"), (6.0, "Classifier", "#F8CECC"), (7.9, "Normal /\nArrhythmia", "#E1D5E7")]
for x, t, c in steps:
    ax.add_patch(plt.Rectangle((x, 0.35), 1.5, 1.0, facecolor=c, edgecolor="#333"))
    ax.text(x + 0.75, 0.85, t, ha="center", va="center", fontsize=8, fontweight="bold")
for x in [1.8, 3.7, 5.6, 7.5]:
    ax.annotate("", xy=(x + 0.15, 0.85), xytext=(x + 0.05, 0.85), arrowprops=dict(arrowstyle="->", lw=1.5))
ax.set_title("ECG Biopotential Analysis Pipeline (Lecture Framework)", fontweight="bold", y=1.08)
save(fig, "fig24_ecg_pipeline")

print("ECG figures saved. AUC=", round(auc, 3), "r=", round(r, 3))
