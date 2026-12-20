"""Reproduce AdaptivePump SKAB evaluation and write benchmark pickle/JSON outputs."""

from __future__ import annotations

import contextlib
import glob
import io
import json
import os
import pickle
import re
import sys

import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from core.adaptive_pump import AdaptivePumpMonitor, PumpMonitorConfig, extract_from_dataframe  # noqa: E402
from core.metrics import chp_score  # noqa: E402


def parse_chp(txt: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in txt.splitlines():
        s = line.strip()
        for key in ("F1 metric", "False Alarm Rate", "Missing Alarm Rate", "Standard", "LowFP", "LowFN"):
            if s.startswith(key):
                nums = re.findall(r"[-+]?\d*\.?\d+", s[len(key) :])
                if nums:
                    out[key] = float(nums[-1])
    return out


def count_events(trues_c, preds_c, window_s: int = 60) -> tuple[int, int, int]:
    missed = fps = total = 0
    for yt, yp in zip(trues_c, preds_c):
        cp_times = yt.index[yt.to_numpy(int) == 1]
        al_times = yp.index[yp.to_numpy(int) == 1]
        total += len(cp_times)
        matched = set()
        for t in cp_times:
            hits = [
                j
                for j, a in enumerate(al_times)
                if pd.Timedelta(0) <= (a - t) <= pd.Timedelta(seconds=window_s)
            ]
            if not hits:
                missed += 1
            else:
                matched.update(hits)
        fps += len(al_times) - len(matched)
    return missed, fps, total


def load_skab_ordered() -> tuple[list[tuple[str, pd.DataFrame]], pd.DataFrame]:
    """Load the 34 anomaly CSVs in the exact file order of results-T2.pkl."""
    t2_path = os.path.join(REPO_ROOT, "results", "results-T2.pkl")
    with open(t2_path, "rb") as f:
        ref = pickle.load(f)

    files = sorted(
        glob.glob(os.path.join(REPO_ROOT, "data", "valve1", "*.csv"))
        + glob.glob(os.path.join(REPO_ROOT, "data", "valve2", "*.csv"))
        + glob.glob(os.path.join(REPO_ROOT, "data", "other", "*.csv"))
    )
    by_key: dict[tuple[pd.Timestamp, int], tuple[str, pd.DataFrame]] = {}
    for path in files:
        rel = os.path.relpath(path, os.path.join(REPO_ROOT, "data"))
        df = pd.read_csv(path, sep=";", index_col="datetime", parse_dates=True)
        by_key[(df.index[400], len(df) - 400)] = (rel, df)

    ordered = [by_key[(s.index[0], len(s))] for s in ref]
    af_path = os.path.join(REPO_ROOT, "data", "anomaly-free", "anomaly-free.csv")
    af = pd.read_csv(af_path, sep=";", index_col="datetime", parse_dates=True)
    return ordered, af


def evaluate(
    name: str,
    cfg: PumpMonitorConfig,
    datasets: list[tuple[str, pd.DataFrame]],
    af: pd.DataFrame,
    save_pickle_as: str | None = None,
    train_size: int = 400,
) -> dict:
    trues_o, preds_o, trues_c, preds_c = [], [], [], []
    tp = fp = fn = tn = 0
    for _, df in datasets:
        X = extract_from_dataframe(df, mode=cfg.mode, include_vib_std=cfg.include_vib_std)
        alarms, events, _ = AdaptivePumpMonitor(cfg).fit_predict(X, train_size=train_size)
        yo = df["anomaly"].iloc[train_size:]
        yc = df["changepoint"].iloc[train_size:]
        po = pd.Series(alarms, index=yo.index, dtype="int64")
        pc = pd.Series(events, index=yc.index, dtype="int64")
        trues_o.append(yo)
        preds_o.append(po)
        trues_c.append(yc)
        preds_c.append(pc)
        yt = yo.to_numpy(int)
        tp += int(np.sum((yt == 1) & (alarms == 1)))
        fp += int(np.sum((yt == 0) & (alarms == 1)))
        fn += int(np.sum((yt == 1) & (alarms == 0)))
        tn += int(np.sum((yt == 0) & (alarms == 0)))

    if save_pickle_as:
        out_pkl = os.path.join(REPO_ROOT, "results", save_pickle_as)
        with open(out_pkl, "wb") as f:
            pickle.dump(preds_o, f)

    X_af = extract_from_dataframe(af, mode=cfg.mode, include_vib_std=cfg.include_vib_std)
    af_alarms, _, _ = AdaptivePumpMonitor(cfg).fit_predict(X_af, train_size=train_size)

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        chp_score(trues_o, preds_o, metric="binary")
        chp_score(trues_c, preds_c, metric="nab", window_width="60s", anomaly_window_destination="righter")
    m = parse_chp(buf.getvalue())
    missed, fps, total_cp = count_events(trues_c, preds_c, window_s=60)
    f1_exact = 2 * tp / (2 * tp + fp + fn)
    return {
        "name": name,
        "mode": cfg.mode,
        "score_mode": cfg.score_mode,
        "update_rule": cfg.update_rule,
        "include_vib_std": cfg.include_vib_std,
        "f1": round(f1_exact, 4),
        "far_pct": m.get("False Alarm Rate"),
        "mar_pct": m.get("Missing Alarm Rate"),
        "nab_standard": m.get("Standard"),
        "nab_low_fp": m.get("LowFP"),
        "nab_low_fn": m.get("LowFN"),
        "missed_cps": missed,
        "false_positives": fps,
        "total_cps": total_cp,
        "anomaly_free_15m_pct": round(float(np.mean(af_alarms[:1000]) * 100.0), 2),
        "anomaly_free_2p5h_pct": round(float(np.mean(af_alarms[:8600]) * 100.0), 2),
        "anomaly_free_full_pct": round(float(np.mean(af_alarms) * 100.0), 2),
        "pickle": save_pickle_as,
    }


def main() -> None:
    datasets, af = load_skab_ordered()
    specs = [
        (
            "AdaptivePump-4D (LW)",
            PumpMonitorConfig(mode="4d", score_mode="mahalanobis", update_rule="smooth"),
            "results-AdaptivePump_4D.pkl",
        ),
        (
            "AdaptivePump-3D (LW)",
            PumpMonitorConfig(mode="3d", score_mode="mahalanobis", update_rule="smooth"),
            None,
        ),
        (
            "AdaptivePump-4D+vib_std10 (LW)",
            PumpMonitorConfig(mode="4d", score_mode="mahalanobis", update_rule="smooth", include_vib_std=True),
            None,
        ),
        (
            "AdaptivePump-4D-Conformal",
            PumpMonitorConfig(mode="4d", score_mode="conformal_fisher", update_rule="smooth"),
            "results-AdaptivePump_Conformal.pkl",
        ),
    ]
    rows = []
    for name, cfg, pkl_name in specs:
        res = evaluate(name, cfg, datasets, af, save_pickle_as=pkl_name)
        rows.append(res)
        print(
            f"{name:32s} | F1={res['f1']:.4f} FAR={res['far_pct']:5.2f}% MAR={res['mar_pct']:5.2f}% "
            f"| NAB={res['nab_standard']:5.2f} LowFP={res['nab_low_fp']:5.2f} LowFN={res['nab_low_fn']:5.2f} "
            f"miss={res['missed_cps']:2d} FP={res['false_positives']:3d} "
            f"| AF15m={res['anomaly_free_15m_pct']:4.1f}% AF2.5h={res['anomaly_free_2p5h_pct']:5.1f}%"
        )

    out_json = os.path.join(REPO_ROOT, "results", "adaptive_pump_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset_count": len(datasets),
                "train_size": 400,
                "nab_window": "60s right-sided",
                "models": rows,
            },
            f,
            indent=2,
        )
    print(f"Wrote {out_json}")


if __name__ == "__main__":
    main()
