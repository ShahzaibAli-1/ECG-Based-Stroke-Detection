"""Append ECG biopotential analysis section to the stroke analysis notebook."""
import json
from pathlib import Path

NB = Path(__file__).parent.parent / "Clinical_Stroke_Analysis.ipynb"

new_cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "---\n",
            "# Part B: ECG Biopotential Analysis\n",
            "\n",
            "This section follows the **lecture biopotential example**:\n",
            "> *\"Can ECG biopotential signals help detect arrhythmia?\"*\n",
            "\n",
            "**Pipeline:** ECG signal → extract features (R-R interval, QRS width, heart rate, HRV) → classify rhythm (Normal vs Arrhythmia)\n",
            "\n",
            "**Data sources:**\n",
            "1. **MIT-BIH Arrhythmia Database** (PhysioNet) — real ECG windows with rhythm labels\n",
            "2. **Stroke dataset + ECG proxies** — cardiometabolic ECG biopotential features merged for multimodal stroke risk analysis"
        ],
    },
    {
        "cell_type": "code",
        "metadata": {},
        "source": [
            "ECG_PATH = Path(\"archive (8)\") / \"ecg_biopotential_features.csv\"\n",
            "STROKE_ECG_PATH = Path(\"archive (7)\") / \"healthcare-dataset-stroke-data-ecg.csv\"\n",
            "\n",
            "ecg_df = pd.read_csv(ECG_PATH)\n",
            "stroke_ecg = pd.read_csv(STROKE_ECG_PATH)\n",
            "\n",
            "print(f\"MIT-BIH ECG windows: {len(ecg_df):,}\")\n",
            "print(ecg_df[\"rhythm_label\"].value_counts())\n",
            "print(f\"\\nStroke + ECG proxy dataset: {stroke_ecg.shape}\")\n",
            "stroke_ecg[[\"age\", \"heart_disease\", \"heart_rate_bpm\", \"rr_interval_ms\", \"qrs_duration_ms\", \"ecg_rhythm_risk\", \"stroke\"]].head()"
        ],
        "outputs": [],
        "execution_count": None,
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## B1. ECG Clinical Question & Feature Definition\n",
            "\n",
            "| Role | ECG Biopotential Variables |\n",
            "|------|---------------------------|\n",
            "| **Features** | heart_rate_bpm, rr_interval_ms, qrs_duration_ms, hrv_sdnn_ms |\n",
            "| **Label** | rhythm_label: Normal / Arrhythmia (MIT-BIH) |\n",
            "| **Outcome type** | Binary classification |"
        ],
    },
    {
        "cell_type": "code",
        "metadata": {},
        "source": [
            "# ECG descriptive statistics\n",
            "ecg_stats = pd.DataFrame({\n",
            "    col: ecg_df[col].agg([\"mean\", \"median\", \"std\", \"min\", \"max\"])\n",
            "    for col in [\"heart_rate_bpm\", \"rr_interval_ms\", \"qrs_duration_ms\", \"hrv_sdnn_ms\"]\n",
            "}).T.round(2)\n",
            "print(\"ECG Biopotential Feature Statistics (MIT-BIH):\")\n",
            "display(ecg_stats)\n",
            "\n",
            "ecg_group = ecg_df.groupby(\"rhythm_label\")[[\"heart_rate_bpm\", \"rr_interval_ms\", \"qrs_duration_ms\"]].mean().round(2)\n",
            "print(\"\\nMean ECG features by rhythm class:\")\n",
            "display(ecg_group)"
        ],
        "outputs": [],
        "execution_count": None,
    },
    {
        "cell_type": "code",
        "metadata": {},
        "source": [
            "# Visualize ECG sample waveform from MIT-BIH (record 100)\n",
            "import wfdb\n",
            "\n",
            "record = wfdb.rdrecord(\"100\", pn_dir=\"mitdb/1.0.0/\")\n",
            "sig = record.p_signal[:3600, 0]  # first 10 seconds at 360 Hz\n",
            "t = np.arange(len(sig)) / record.fs\n",
            "\n",
            "fig, ax = plt.subplots(figsize=(12, 3))\n",
            "ax.plot(t, sig, color=\"#2E86AB\", lw=0.8)\n",
            "ax.set_xlabel(\"Time (seconds)\")\n",
            "ax.set_ylabel(\"Amplitude (mV)\")\n",
            "ax.set_title(\"Sample ECG Biopotential Signal — MIT-BIH Record 100 (Lead II, 10 sec)\")\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ],
        "outputs": [],
        "execution_count": None,
    },
    {
        "cell_type": "code",
        "metadata": {},
        "source": [
            "# ECG visualizations: histogram + boxplot by rhythm\n",
            "fig, axes = plt.subplots(1, 2, figsize=(12, 4))\n",
            "axes[0].hist(ecg_df[\"rr_interval_ms\"], bins=40, color=\"teal\", alpha=0.8, edgecolor=\"white\")\n",
            "axes[0].set_title(\"Histogram — R-R Interval Distribution\")\n",
            "axes[0].set_xlabel(\"R-R Interval (ms)\")\n",
            "\n",
            "sns.boxplot(data=ecg_df, x=\"rhythm_label\", y=\"heart_rate_bpm\", hue=\"rhythm_label\",\n",
            "            palette={\"Normal\": \"#4C72B0\", \"Arrhythmia\": \"#C44E52\"}, ax=axes[1], legend=False)\n",
            "axes[1].set_title(\"Box Plot — Heart Rate by Rhythm Class\")\n",
            "axes[1].set_xlabel(\"\")\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ],
        "outputs": [],
        "execution_count": None,
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## B2. ECG Correlation Analysis (Lecture Slide 18)\n",
            "\n",
            "**Clinical ECG example:** R-R interval ↑ → Heart rate ↓ (**negative correlation**)\n",
            "\n",
            "This inverse relationship is expected because HR (bpm) = 60,000 / RR (ms)."
        ],
    },
    {
        "cell_type": "code",
        "metadata": {},
        "source": [
            "r_rr_hr, p_rr_hr = stats.pearsonr(ecg_df[\"rr_interval_ms\"], ecg_df[\"heart_rate_bpm\"])\n",
            "print(f\"R-R Interval vs Heart Rate: r = {r_rr_hr:.3f}, p = {p_rr_hr:.2e}\")\n",
            "print(\"→ Negative correlation (as expected physiologically)\")\n",
            "\n",
            "fig, ax = plt.subplots(figsize=(7, 5))\n",
            "colors = ecg_df[\"rhythm_label\"].map({\"Normal\": \"#4C72B0\", \"Arrhythmia\": \"#C44E52\"})\n",
            "ax.scatter(ecg_df[\"rr_interval_ms\"], ecg_df[\"heart_rate_bpm\"], c=colors, alpha=0.3, s=10)\n",
            "ax.set_xlabel(\"R-R Interval (ms)\")\n",
            "ax.set_ylabel(\"Heart Rate (bpm)\")\n",
            "ax.set_title(f\"ECG Biopotential Correlation: R-R Interval vs Heart Rate (r = {r_rr_hr:.3f})\")\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ],
        "outputs": [],
        "execution_count": None,
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## B3. ECG Rhythm Classification Model\n",
            "\n",
            "Predict **Normal vs Arrhythmia** from extracted ECG biopotential features."
        ],
    },
    {
        "cell_type": "code",
        "metadata": {},
        "source": [
            "X_ecg = ecg_df[[\"heart_rate_bpm\", \"rr_interval_ms\", \"qrs_duration_ms\", \"hrv_sdnn_ms\"]]\n",
            "y_ecg = (ecg_df[\"rhythm_label\"] == \"Arrhythmia\").astype(int)\n",
            "\n",
            "X_tr, X_te, y_tr, y_te = train_test_split(X_ecg, y_ecg, test_size=0.2, random_state=RANDOM_STATE, stratify=y_ecg)\n",
            "\n",
            "ecg_model = Pipeline([\n",
            "    (\"scaler\", StandardScaler()),\n",
            "    (\"clf\", LogisticRegression(max_iter=1000, class_weight=\"balanced\", random_state=RANDOM_STATE)),\n",
            "])\n",
            "ecg_model.fit(X_tr, y_tr)\n",
            "y_ecg_pred = ecg_model.predict(X_te)\n",
            "y_ecg_prob = ecg_model.predict_proba(X_te)[:, 1]\n",
            "\n",
            "print(\"ECG Rhythm Classification (MIT-BIH features):\")\n",
            "print(f\"Accuracy:  {accuracy_score(y_te, y_ecg_pred):.3f}\")\n",
            "print(f\"ROC-AUC:   {roc_auc_score(y_te, y_ecg_prob):.3f}\")\n",
            "print(classification_report(y_te, y_ecg_pred, target_names=[\"Normal\", \"Arrhythmia\"]))"
        ],
        "outputs": [],
        "execution_count": None,
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## B4. Multimodal Analysis: Stroke + ECG Biopotential Features\n",
            "\n",
            "Integrate ECG proxy features into stroke prediction to demonstrate **multimodal clinical analytics**."
        ],
    },
    {
        "cell_type": "code",
        "metadata": {},
        "source": [
            "df_ecg = stroke_ecg.copy()\n",
            "df_ecg[\"bmi\"] = pd.to_numeric(df_ecg[\"bmi\"], errors=\"coerce\").fillna(df_ecg[\"bmi\"].median())\n",
            "\n",
            "FEATURES_ECG = FEATURE_COLS + [\"heart_rate_bpm\", \"rr_interval_ms\", \"qrs_duration_ms\", \"hrv_sdnn_ms\", \"ecg_rhythm_risk\"]\n",
            "X2 = df_ecg[FEATURES_ECG]\n",
            "y2 = df_ecg[\"stroke\"]\n",
            "\n",
            "X2_train, X2_test, y2_train, y2_test = train_test_split(X2, y2, test_size=0.2, random_state=RANDOM_STATE, stratify=y2)\n",
            "\n",
            "num_ecg = numeric_features + [\"heart_rate_bpm\", \"rr_interval_ms\", \"qrs_duration_ms\", \"hrv_sdnn_ms\", \"ecg_rhythm_risk\"]\n",
            "pre2 = ColumnTransformer([\n",
            "    (\"num\", StandardScaler(), num_ecg + binary_features),\n",
            "    (\"cat\", OneHotEncoder(handle_unknown=\"ignore\", sparse_output=False), categorical_features),\n",
            "])\n",
            "model2 = Pipeline([\n",
            "    (\"pre\", pre2),\n",
            "    (\"clf\", LogisticRegression(max_iter=1000, class_weight=\"balanced\", random_state=RANDOM_STATE)),\n",
            "])\n",
            "model2.fit(X2_train, y2_train)\n",
            "y2_prob = model2.predict_proba(X2_test)[:, 1]\n",
            "y2_pred = model2.predict(X2_test)\n",
            "\n",
            "print(\"Stroke Model WITH ECG Features:\")\n",
            "print(f\"Accuracy:  {accuracy_score(y2_test, y2_pred):.3f}\")\n",
            "print(f\"ROC-AUC:   {roc_auc_score(y2_test, y2_prob):.3f}\")\n",
            "print(\"\\nComparison — Original vs ECG-enhanced:\")\n",
            "print(f\"  Original AUC: {roc_auc_score(y_test, y_prob):.3f}\")\n",
            "print(f\"  ECG-enhanced AUC: {roc_auc_score(y2_test, y2_prob):.3f}\")"
        ],
        "outputs": [],
        "execution_count": None,
    },
    {
        "cell_type": "code",
        "metadata": {},
        "source": [
            "# ECG rhythm risk stratification vs stroke rate\n",
            "strata_ecg = df_ecg.groupby(\"ecg_rhythm_risk\")[\"stroke\"].agg([\"count\", \"mean\"]).round(4)\n",
            "strata_ecg.columns = [\"N\", \"Stroke Rate\"]\n",
            "strata_ecg[\"Stroke Rate %\"] = (strata_ecg[\"Stroke Rate\"] * 100).round(2)\n",
            "print(\"Stratified stroke rate by ECG rhythm risk score (0–3):\")\n",
            "display(strata_ecg)\n",
            "\n",
            "fig, ax = plt.subplots(figsize=(7, 4))\n",
            "ax.bar(strata_ecg.index.astype(str), strata_ecg[\"Stroke Rate %\"], color=\"mediumpurple\")\n",
            "ax.set_xlabel(\"ECG Rhythm Risk Score\")\n",
            "ax.set_ylabel(\"Stroke Rate (%)\")\n",
            "ax.set_title(\"Stratified Analysis — Stroke Rate by ECG Rhythm Risk\")\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ],
        "outputs": [],
        "execution_count": None,
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## B5. ECG Clinical Interpretation\n",
            "\n",
            "- **R-R interval and heart rate** show strong negative correlation, matching the lecture's ECG biopotential example.\n",
            "- **MIT-BIH rhythm classification** demonstrates the signal → features → label pipeline for arrhythmia detection.\n",
            "- **ECG proxy features** in the stroke dataset enable multimodal risk analysis linking cardiovascular electrical activity to stroke outcomes.\n",
            "- ECG features should be validated against real clinical ECG recordings before deployment."
        ],
    },
]

with open(NB, encoding="utf-8") as f:
    nb = json.load(f)

nb["cells"].extend(new_cells)

with open(NB, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print(f"Added {len(new_cells)} ECG cells. Total cells: {len(nb['cells'])}")
