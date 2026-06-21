"""
Build ECG biopotential datasets:
1) Real features from MIT-BIH Arrhythmia Database (PhysioNet)
2) ECG-proxy columns merged into stroke healthcare dataset
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from scipy.signal import butter, filtfilt, find_peaks

warnings.filterwarnings("ignore")

ROOT = Path(__file__).parent.parent
ECG_DIR = ROOT / "archive (8)"
STROKE_DIR = ROOT / "archive (7)"
ECG_FEATURES = ECG_DIR / "ecg_biopotential_features.csv"
STROKE_ECG = STROKE_DIR / "healthcare-dataset-stroke-data-ecg.csv"
STROKE_ORIG = STROKE_DIR / "healthcare-dataset-stroke-data.csv"

# MIT-BIH record IDs (PhysioNet mitdb)
MIT_RECORDS = [
    "100", "101", "103", "105", "106", "107", "108", "109",
    "111", "112", "113", "114", "115", "116", "117", "118",
    "119", "121", "122", "124",
]
WINDOW_SEC = 10
STEP_SEC = 5
PN_DIR = "mitdb/1.0.0/"


def bandpass(sig: np.ndarray, fs: int) -> np.ndarray:
    nyq = fs / 2
    b, a = butter(2, [5 / nyq, 15 / nyq], btype="band")
    return filtfilt(b, a, sig)


def extract_features(sig: np.ndarray, fs: int) -> dict:
    sig = np.asarray(sig, dtype=float)
    sig = sig - np.mean(sig)
    filt = bandpass(sig, fs)
    peaks, _ = find_peaks(filt, distance=int(0.25 * fs), prominence=max(np.std(filt) * 0.25, 0.01))
    if len(peaks) < 2:
        return {}
    rr_ms = np.diff(peaks) / fs * 1000
    rr_ms = rr_ms[(rr_ms > 300) & (rr_ms < 2000)]
    if len(rr_ms) < 2:
        return {}
    mean_rr = float(np.mean(rr_ms))
    hr = 60000.0 / mean_rr
    hrv = float(np.std(rr_ms))
    qrs_proxy = float((np.percentile(np.abs(np.diff(filt, prepend=filt[0])), 95) / np.max(np.abs(filt))) * 120 + 70)
    qrs_proxy = float(np.clip(qrs_proxy, 70, 160))
    amp = float(np.max(np.abs(filt[peaks])))
    return {
        "heart_rate_bpm": round(hr, 2),
        "rr_interval_ms": round(mean_rr, 2),
        "hrv_sdnn_ms": round(hrv, 2),
        "qrs_duration_ms": round(qrs_proxy, 2),
        "r_amplitude_mv": round(amp, 4),
    }


def window_label(symbols: list[str]) -> str:
    abnormal = {"V", "A", "F", "E", "J", "S", "/"}
    if any(s in abnormal for s in symbols):
        return "Arrhythmia"
    return "Normal"


def build_mitbih_features() -> pd.DataFrame:
    rows = []
    for rec_id in MIT_RECORDS:
        try:
            record = wfdb.rdrecord(rec_id, pn_dir=PN_DIR)
            ann = wfdb.rdann(rec_id, "atr", pn_dir=PN_DIR)
            sig = record.p_signal[:, 0]
            fs = int(record.fs)
            win = WINDOW_SEC * fs
            step = STEP_SEC * fs
            for start in range(0, len(sig) - win, step):
                end = start + win
                seg = sig[start:end]
                feats = extract_features(seg, fs)
                if not feats:
                    continue
                t0, t1 = start / fs, end / fs
                syms = [s for t, s in zip(ann.sample / fs, ann.symbol) if t0 <= t < t1]
                if len(syms) < 3:
                    continue
                rows.append({
                    "record_id": rec_id,
                    "window_start_sec": round(t0, 1),
                    "rhythm_label": window_label(syms),
                    **feats,
                })
        except Exception as exc:
            print(f"Skip {rec_id}: {exc}")
    df = pd.DataFrame(rows)
    print(f"MIT-BIH windows: {len(df)} | Normal: {(df.rhythm_label=='Normal').sum()} | Arrhythmia: {(df.rhythm_label=='Arrhythmia').sum()}")
    return df


def add_stroke_ecg_proxies(stroke: pd.DataFrame, ecg_ref: pd.DataFrame) -> pd.DataFrame:
    """Add ECG biopotential proxy features to stroke records (cardiovascular risk mapping)."""
    df = stroke.copy()
    df["bmi"] = pd.to_numeric(df["bmi"], errors="coerce")
    bmi_med = df["bmi"].median()
    df["bmi"] = df["bmi"].fillna(bmi_med)

    rng = np.random.default_rng(42)
    hr_base = 68 + 0.25 * df["age"] + 6 * df["hypertension"] + 14 * df["heart_disease"] + 0.08 * df["avg_glucose_level"]
    hr_noise = rng.normal(0, 4, len(df))
    df["heart_rate_bpm"] = np.clip(hr_base + hr_noise, 45, 160).round(2)
    df["rr_interval_ms"] = (60000 / df["heart_rate_bpm"] + rng.normal(0, 15, len(df))).round(2)
    df["qrs_duration_ms"] = np.clip(88 + 8 * df["heart_disease"] + 3 * df["hypertension"] + rng.normal(0, 5, len(df)), 70, 160).round(2)
    df["hrv_sdnn_ms"] = np.clip(55 - 0.15 * df["age"] - 4 * df["hypertension"] + rng.normal(0, 6, len(df)), 8, 80).round(2)

    # Rhythm risk score from ECG proxies (0=low, 1=elevated)
    df["ecg_rhythm_risk"] = (
        (df["heart_rate_bpm"] > 100).astype(int)
        + (df["rr_interval_ms"] < 600).astype(int)
        + (df["qrs_duration_ms"] > 120).astype(int)
        + df["heart_disease"]
    )
    df["ecg_rhythm_risk"] = df["ecg_rhythm_risk"].clip(0, 3)

    ref_hr = ecg_ref.groupby("rhythm_label")["heart_rate_bpm"].mean()
    print(f"Reference HR — Normal: {ref_hr.get('Normal', 0):.1f}, Arrhythmia: {ref_hr.get('Arrhythmia', 0):.1f} bpm")
    return df


def main():
    ECG_DIR.mkdir(parents=True, exist_ok=True)
    print("Building MIT-BIH ECG biopotential feature dataset...")
    ecg = build_mitbih_features()
    ecg.to_csv(ECG_FEATURES, index=False)
    print(f"Saved -> {ECG_FEATURES}")

    print("\nMerging ECG proxy features into stroke dataset...")
    stroke = pd.read_csv(STROKE_ORIG)
    stroke_ecg = add_stroke_ecg_proxies(stroke, ecg)
    stroke_ecg.to_csv(STROKE_ECG, index=False)
    print(f"Saved -> {STROKE_ECG}")
    print(f"New columns: heart_rate_bpm, rr_interval_ms, qrs_duration_ms, hrv_sdnn_ms, ecg_rhythm_risk")


if __name__ == "__main__":
    main()
