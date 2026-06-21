"""Generate section-specific figures for the IEEE stroke research paper."""
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import FancyBboxPatch
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
plt.rcParams.update({"font.size": 9, "figure.dpi": 150})

OUT = Path(__file__).parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42

df_raw = pd.read_csv(Path(__file__).parent.parent / "archive (7)" / "healthcare-dataset-stroke-data.csv")
df = df_raw.copy()
df["bmi"] = pd.to_numeric(df["bmi"], errors="coerce")
df["bmi"] = df["bmi"].fillna(df["bmi"].median())
df["stroke_label"] = df["stroke"].map({0: "No Stroke", 1: "Stroke"})
df["age_group"] = pd.cut(
    df["age"], bins=[0, 45, 65, 120],
    labels=["Young\n(<45)", "Middle\n(45-64)", "Elderly\n(65+)"], right=False,
)
df["hypertension_label"] = df["hypertension"].map({0: "No HTN", 1: "HTN"})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


# Section I — Introduction
fig, ax = plt.subplots(figsize=(7, 4))
ax.set_xlim(0, 10)
ax.set_ylim(0, 6)
ax.axis("off")
ax.text(5, 5.5, "Clinical Question to Prediction Task", ha="center", fontsize=11, fontweight="bold")
boxes = [
    (0.4, 3.7, 2.7, 1.3, "#E8F4FD", "Clinical Question", "Can demographics and\nclinical labs identify\nstroke risk?"),
    (3.55, 3.7, 2.7, 1.3, "#FFF3E0", "Features", "Age, BMI, Glucose,\nHTN, Heart Disease"),
    (6.7, 3.7, 2.7, 1.3, "#FCE4EC", "Label", "Stroke: Yes/No\n(Classification)"),
    (2.0, 1.4, 2.7, 1.2, "#E8F5E9", "Exploratory Analysis", "Stats, plots,\ncorrelation"),
    (5.3, 1.4, 2.7, 1.2, "#EDE7F6", "Predictive Model", "Logistic\nRegression"),
]
for x, y, w, h, c, t, txt in boxes:
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", facecolor=c, edgecolor="#333", lw=1.2))
    ax.text(x + w / 2, y + h - 0.28, t, ha="center", fontweight="bold", fontsize=8)
    ax.text(x + w / 2, y + h / 2 - 0.2, txt, ha="center", fontsize=7.5)
for x1, y1, x2, y2 in [(3.1, 4.35, 3.55, 4.35), (6.25, 4.35, 6.7, 4.35), (4.2, 3.7, 3.35, 2.6), (5.8, 3.7, 6.65, 2.6)]:
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", color="#555", lw=1.5))
save(fig, "fig1_intro_mapping")

# Section II — Workflow
fig, ax = plt.subplots(figsize=(8, 5))
steps = [
    "1. Clinical Question", "2. Data Collection", "3. Data Cleaning",
    "4. Features & Labels", "5. Statistics & Visuals",
    "6. Correlation & Stratification", "7. Predictive Model", "8. Clinical Interpretation",
]
colors = plt.cm.Blues(np.linspace(0.35, 0.85, 8))
for i, (s, c) in enumerate(zip(steps, colors)):
    y = 7 - i
    ax.add_patch(FancyBboxPatch((0.8, y - 0.35), 6.4, 0.7, boxstyle="round,pad=0.02", facecolor=c, edgecolor="white"))
    ax.text(4, y, s, ha="center", va="center", color="white", fontweight="bold", fontsize=8)
    if i < 7:
        ax.annotate("", xy=(4, y - 0.45), xytext=(4, y - 0.65), arrowprops=dict(arrowstyle="->", color="gray", lw=1.5))
ax.set_xlim(0, 8)
ax.set_ylim(0, 8)
ax.axis("off")
ax.set_title("Eight-Step Healthcare Analytics Pipeline", fontweight="bold", fontsize=11)
save(fig, "fig2_workflow")

# Section III — Dataset quality
fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
axes[0].pie(
    [249, 4861], labels=["Stroke (4.9%)", "No Stroke (95.1%)"],
    autopct="%1.1f%%", colors=["#C44E52", "#4C72B0"], startangle=90,
)
axes[0].set_title("Target Class Distribution (N=5110)")
bars = axes[1].bar(["Complete BMI", "Missing BMI\n(imputed)"], [4909, 201], color=["#2ecc71", "#e74c3c"])
axes[1].set_title("BMI Missingness Profile")
axes[1].set_ylabel("Patients")
for b in bars:
    axes[1].text(b.get_x() + b.get_width() / 2, b.get_height() + 40, str(int(b.get_height())), ha="center")
fig.tight_layout()
save(fig, "fig3_dataset_quality")

# Section III — Feature composition
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.barh(["Label (1)", "Categorical (5)", "Binary (2)", "Numeric (3)"], [1, 5, 2, 3], color=["#e74c3c", "#e67e22", "#9b59b6", "#3498db"])
ax.set_xlabel("Count")
ax.set_title("Dataset Attribute Composition")
save(fig, "fig4_dataset_attributes")

# Section IV — EDA glucose skew
glucose = df["avg_glucose_level"]
fig, ax = plt.subplots(figsize=(5, 4))
ax.hist(glucose, bins=40, color="steelblue", alpha=0.75, edgecolor="white")
ax.axvline(glucose.mean(), color="red", ls="--", lw=2, label=f"Mean = {glucose.mean():.1f}")
ax.axvline(glucose.median(), color="green", ls="-.", lw=2, label=f"Median = {glucose.median():.1f}")
ax.set_xlabel("Average Glucose (mg/dL)")
ax.set_ylabel("Frequency")
ax.set_title("Right-Skewed Glucose Distribution")
ax.legend()
save(fig, "fig5_eda_glucose")

# Section IV — Group comparison
fig, ax = plt.subplots(figsize=(6, 4))
labels = ["Age\n(years)", "Glucose\n(mg/dL)", "BMI\n(kg/m²)"]
no_vals = [df[df.stroke == 0]["age"].mean(), df[df.stroke == 0]["avg_glucose_level"].mean(), df[df.stroke == 0]["bmi"].mean()]
st_vals = [df[df.stroke == 1]["age"].mean(), df[df.stroke == 1]["avg_glucose_level"].mean(), df[df.stroke == 1]["bmi"].mean()]
x = np.arange(3)
ax.bar(x - 0.2, no_vals, 0.4, label="No Stroke", color="#4C72B0")
ax.bar(x + 0.2, st_vals, 0.4, label="Stroke", color="#C44E52")
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.legend()
ax.set_title("Mean Clinical Values by Stroke Outcome")
save(fig, "fig6_eda_groups")

# Section IV — Comorbidity
fig, ax = plt.subplots(figsize=(6, 4))
comorb = pd.DataFrame({
    "Condition": ["Hypertension", "Heart Disease", "Both", "Neither"],
    "Rate": [
        df[df.hypertension == 1]["stroke"].mean() * 100,
        df[df.heart_disease == 1]["stroke"].mean() * 100,
        df[(df.hypertension == 1) & (df.heart_disease == 1)]["stroke"].mean() * 100,
        df[(df.hypertension == 0) & (df.heart_disease == 0)]["stroke"].mean() * 100,
    ],
})
ax.bar(comorb["Condition"], comorb["Rate"], color=["#E74C3C", "#AF601A", "#922B21", "#5DADE2"])
ax.set_ylabel("Stroke Rate (%)")
ax.set_title("Stroke Rate by Comorbidity Profile")
for i, v in enumerate(comorb["Rate"]):
    ax.text(i, v + 0.3, f"{v:.1f}%", ha="center")
save(fig, "fig7_eda_comorbidity")

# Section IV — Boxplots
fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
sns.boxplot(data=df, x="stroke_label", y="avg_glucose_level", hue="stroke_label", ax=axes[0], palette={"No Stroke": "#4C72B0", "Stroke": "#C44E52"}, legend=False)
axes[0].set_title("Glucose by Outcome")
axes[0].set_xlabel("")
sns.boxplot(data=df, x="stroke_label", y="age", hue="stroke_label", ax=axes[1], palette={"No Stroke": "#4C72B0", "Stroke": "#C44E52"}, legend=False)
axes[1].set_title("Age by Outcome")
axes[1].set_xlabel("")
fig.tight_layout()
save(fig, "fig8_eda_boxplots")

# Section IV — Outliers
q1, q3 = glucose.quantile(0.25), glucose.quantile(0.75)
upper = q3 + 1.5 * (q3 - q1)
fig, ax = plt.subplots(figsize=(5, 4))
sns.boxplot(data=df, y="avg_glucose_level", color="#85C1E9", ax=ax)
ax.axhline(upper, color="red", ls="--", label=f"Upper fence = {upper:.1f}")
ax.set_title("IQR Outlier Detection — Glucose")
ax.legend()
save(fig, "fig9_eda_outliers")

# Section V — Correlation heatmap
cols = ["age", "avg_glucose_level", "bmi", "hypertension", "heart_disease", "stroke"]
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(df[cols].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax, square=True)
lab = ["Age", "Glucose", "BMI", "HTN", "Heart Dis.", "Stroke"]
ax.set_xticklabels(lab, rotation=45, ha="right")
ax.set_yticklabels(lab, rotation=0)
ax.set_title("Pearson Correlation Matrix")
save(fig, "fig10_corr_heatmap")

# Section V — Scatter
fig, ax = plt.subplots(figsize=(6, 5))
for label, color in [("No Stroke", "#4C72B0"), ("Stroke", "#C44E52")]:
    sub = df[df.stroke_label == label]
    ax.scatter(sub["bmi"], sub["avg_glucose_level"], alpha=0.35, s=12, c=color, label=label)
r, _ = stats.pearsonr(df["bmi"], df["avg_glucose_level"])
ax.set_xlabel("BMI (kg/m²)")
ax.set_ylabel("Glucose (mg/dL)")
ax.set_title(f"BMI vs Glucose (Pearson r = {r:.3f})")
ax.legend()
save(fig, "fig11_corr_scatter")

# Section V — Stratified age
fig, ax = plt.subplots(figsize=(6, 4))
rates = df.groupby("age_group", observed=True)["stroke"].mean() * 100
bars = ax.bar(rates.index.astype(str), rates.values, color=["#AED6F1", "#5499C7", "#1A5276"])
ax.set_ylabel("Stroke Rate (%)")
ax.set_title("Stratified Stroke Rate by Age Group")
for b, v in zip(bars, rates.values):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.4, f"{v:.1f}%", ha="center")
save(fig, "fig12_strata_age")

# Section V — Stratified HTN x age
fig, ax = plt.subplots(figsize=(7, 4))
ct = df.groupby(["age_group", "hypertension_label"], observed=True)["stroke"].mean().unstack() * 100
ct.plot(kind="bar", ax=ax, color=["#5DADE2", "#E74C3C"])
ax.set_ylabel("Stroke Rate (%)")
ax.set_title("Stratified Analysis: Age Group x Hypertension")
ax.legend(title="Hypertension")
ax.set_xlabel("Age Group")
save(fig, "fig13_strata_htn")

# Model training
FEATURE_COLS = [
    "age", "gender", "hypertension", "heart_disease", "ever_married",
    "work_type", "Residence_type", "avg_glucose_level", "bmi", "smoking_status",
]
X = df[FEATURE_COLS]
y = df["stroke"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
num = ["age", "avg_glucose_level", "bmi"]
cat = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]
bin_f = ["hypertension", "heart_disease"]
pre = ColumnTransformer([
    ("num", StandardScaler(), num + bin_f),
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
])
model = Pipeline([
    ("pre", pre),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
])
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]
auc = roc_auc_score(y_test, y_prob)

# Section VI — Pipeline architecture
fig, ax = plt.subplots(figsize=(8, 2.5))
ax.set_xlim(0, 10)
ax.set_ylim(0, 2)
ax.axis("off")
blocks = [
    (0.2, "Raw\nFeatures", "#D5E8D4"), (2.0, "Standard\nScaler", "#DAE8FC"),
    (3.8, "One-Hot\nEncoder", "#DAE8FC"), (5.6, "Logistic\nRegression", "#F8CECC"),
    (7.8, "Stroke\nPrediction", "#FFF2CC"),
]
for x, t, c in blocks:
    ax.add_patch(FancyBboxPatch((x, 0.4), 1.5, 1.0, boxstyle="round", facecolor=c, edgecolor="#333"))
    ax.text(x + 0.75, 0.9, t, ha="center", va="center", fontsize=8, fontweight="bold")
for x in [1.7, 3.5, 5.3, 7.5]:
    ax.annotate("", xy=(x + 0.1, 0.9), xytext=(x - 0.1, 0.9), arrowprops=dict(arrowstyle="->", lw=1.5))
ax.set_title("Machine Learning Pipeline Architecture", fontweight="bold", y=1.05)
save(fig, "fig14_model_pipeline")

# Section VI — ROC
fpr, tpr, _ = roc_curve(y_test, y_prob)
fig, ax = plt.subplots(figsize=(5, 4))
ax.plot(fpr, tpr, color="#E67E22", lw=2.5, label=f"AUC = {auc:.3f}")
ax.fill_between(fpr, tpr, alpha=0.15, color="#E67E22")
ax.plot([0, 1], [0, 1], "k--")
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.set_title("ROC Curve — Stroke Classifier")
ax.legend(loc="lower right")
save(fig, "fig15_model_roc")

# Section VI — Confusion matrix
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(4.5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Purples", ax=ax, xticklabels=["No", "Yes"], yticklabels=["No", "Yes"])
ax.set_xlabel("Predicted Stroke")
ax.set_ylabel("Actual Stroke")
ax.set_title("Confusion Matrix (Test Set)")
save(fig, "fig16_model_confusion")

# Section VI — Feature coefficients
fn = num + bin_f + list(pre.named_transformers_["cat"].get_feature_names_out(cat))
coef = model.named_steps["clf"].coef_[0]
imp = sorted(zip(fn, coef), key=lambda x: abs(x[1]), reverse=True)[:10]
fig, ax = plt.subplots(figsize=(7, 4))
names = [n[:28] for n, _ in imp]
vals = [v for _, v in imp]
colors = ["#C44E52" if v > 0 else "#4C72B0" for v in vals]
ax.barh(names[::-1], vals[::-1], color=colors[::-1])
ax.set_xlabel("Logistic Regression Coefficient")
ax.set_title("Top Feature Coefficients (Red = Increased Risk)")
save(fig, "fig17_model_features")

# Section VII — Discussion summary
fig, ax = plt.subplots(figsize=(7, 3.5))
items = ["Age strongly\npredicts stroke", "Glucose is\nright-skewed", "Elderly: 15.5%\nstroke rate", "AUC = 0.844\nbaseline model", "Severe class\nimbalance (4.9%)"]
ax.barh(range(len(items)), [1] * len(items), color=plt.cm.Blues(np.linspace(0.85, 0.35, len(items))))
for i, t in enumerate(items):
    ax.text(0.5, i, t, ha="center", va="center", color="white", fontweight="bold", fontsize=9)
ax.set_yticks([])
ax.set_xticks([])
ax.set_title("Summary of Key Clinical Findings")
save(fig, "fig18_discussion_summary")

print(f"Generated {len(list(OUT.glob('fig*.pdf')))} figures in {OUT}")
