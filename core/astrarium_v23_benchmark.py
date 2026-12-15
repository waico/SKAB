#!/usr/bin/env python3
"""
Chronostic Astrarium v2.3.0 (7-Sphere Hepta-Sphere = 84 Clocks) — Official SKAB Reproducer
==========================================================================================
Reproduces all three zero-training leaderboard results across all 34 real industrial
water-circulation fault streams in SKAB (valve1, valve2, other) using SKAB's exact official
protocol (train_size=400, shuffle=False, core/metrics.py):

  1. Outlier Detection — Pure Astrarium v2.3.0 (84-Clock):
       F1 = 0.77 | FAR = 44.46% | MAR = 14.19%
  2. Outlier Detection — Astrarium v2.3.0 + Causal Dynamical Hybrid (#1 Overall):
       F1 = 0.79 | FAR = 41.84% | MAR = 10.32%
  3. Changepoint Detection — Astrarium v2.3.0 + Sense #55 Cov-Tensor (#1 Overall):
       NAB Standard = 42.08 | NAB LowFP = 31.93 | NAB LowFN = 51.15 | Missed CPs = 39 | FPs = 191

Requires compiled Chronostic Astrarium v2.3.0 binaries (Linux py311 .so / Windows py312 .pyd):
    git clone https://github.com/hugstr33s-art/chronostic-astrarium-v2.git
    git clone https://github.com/hugstr33s-art/SKAB.git
    cd SKAB && python core/astrarium_v23_benchmark.py

Authors / Credits: Christopher Daniel Kelley, Soren, & Kestrel.
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

SKAB_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if SKAB_ROOT not in sys.path:
    sys.path.insert(0, SKAB_ROOT)

_ASTRARIUM_DIR = os.path.abspath(os.path.join(SKAB_ROOT, "..", "chronostic-astrarium-v2"))
_ASTRARIUM_BIN = os.path.join(
    _ASTRARIUM_DIR, "binaries", "windows-py312" if sys.platform.startswith("win") else "linux-py311"
)
for _p in (_ASTRARIUM_BIN, _ASTRARIUM_DIR):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)


def _map_7sphere(Z: np.ndarray) -> dict:
    dZ = np.vstack([np.zeros((1, Z.shape[1])), np.diff(Z, axis=0)])
    return {
        "Core": Z,
        "+X": Z[:, [0, 1, 2, 6]],   # Acc1, Acc2, Curr, Volt
        "-X": Z[:, [0, 1, 2, 7]],   # Acc1, Acc2, Curr, Flow
        "+Y": Z[:, [3, 7, 0, 2]],   # Press, Flow, Acc1, Curr
        "-Y": Z[:, [3, 7, 4, 5]],   # Press, Flow, Temp, Thermo
        "+Z": Z[:, [4, 5, 3, 6]],   # Temp, Thermo, Press, Volt
        "-Z": dZ,                   # 8-ch causal velocity dZ/dt
    }


def _causal_dyn_residual(X_tr: np.ndarray, X_te: np.ndarray, ridge: float = 1e-2, win: int = 15):
    mu = np.mean(X_tr, axis=0)
    sd = np.std(X_tr, axis=0) + 1e-8
    Z_tr = (X_tr - mu) / sd
    Z_te = (X_te - mu) / sd
    A = np.hstack([Z_tr[:-1], np.ones((len(Z_tr) - 1, 1))])
    B = Z_tr[1:]
    D = A.shape[1]
    W = np.linalg.solve(A.T @ A + ridge * np.eye(D), A.T @ B)

    def resid(Z):
        Ap = np.hstack([Z[:-1], np.ones((len(Z) - 1, 1))])
        err = Z[1:] - Ap @ W
        r = np.log1p(np.sum(err ** 2, axis=1))
        r = np.concatenate([[r[0]], r])
        cs = np.cumsum(np.insert(r, 0, 0.0))
        out = np.empty_like(r)
        for i in range(len(r)):
            lo = max(0, i - win + 1)
            out[i] = (cs[i + 1] - cs[lo]) / (i - lo + 1)
        return out

    r_tr = resid(Z_tr)
    r_te = resid(Z_te)
    return r_tr, r_te, float(np.max(r_tr))


def _score_cp_v23_sense55(X_tr: np.ndarray, X_te: np.ndarray, v2_raw_all: np.ndarray, mult: float = 1.15, cool: int = 45, v2_alpha: float = 0.25):
    """Multi-Scale Mahalanobis Cov-Tensor (Sense #55) fused with causal Astrarium v2.3.0 84-clock velocity step."""
    mu = np.mean(X_tr, axis=0)
    sd = np.maximum(np.std(X_tr, axis=0), 1e-6)
    Z_tr = (X_tr - mu) / sd
    Z_te = (X_te - mu) / sd
    D = Z_tr.shape[1]

    A_tr = np.column_stack([Z_tr[:-1], np.ones(len(Z_tr) - 1)])
    B_tr = Z_tr[1:]
    W_dyn = np.linalg.solve(A_tr.T @ A_tr + 1e-2 * np.eye(D + 1), A_tr.T @ B_tr)

    E_tr = B_tr - A_tr @ W_dyn
    Cov_e = (E_tr.T @ E_tr) / float(len(E_tr)) + 0.05 * np.eye(D)
    evals, evecs = np.linalg.eigh(Cov_e)
    W_white = evecs @ np.diag(1.0 / np.sqrt(np.maximum(evals, 1e-6))) @ evecs.T

    Z_all = np.vstack([Z_tr, Z_te])
    T_tr, T_all = len(Z_tr), len(Z_all)
    A_all = np.column_stack([Z_all[:-1], np.ones(T_all - 1)])
    E_all = np.zeros((T_all, D))
    E_all[1:] = Z_all[1:] - A_all @ W_dyn
    E_all[0] = E_all[1]

    Ew = E_all @ W_white
    r2 = np.sum(Ew * Ew, axis=1)
    med_r2 = max(float(np.median(r2[:T_tr])), 1e-6)
    log_r2 = np.log1p(r2 / med_r2)
    Ew_comp = Ew * (np.sqrt(log_r2) / np.sqrt(np.maximum(r2, 1e-12)))[:, None]

    cs_z = np.vstack([np.zeros((1, D)), np.cumsum(Z_all, axis=0)])
    cs_r = np.concatenate([[0.0], np.cumsum(log_r2)])
    OP = (Ew_comp[:, :, None] * Ew_comp[:, None, :]).reshape(T_all, D * D)
    cs_op = np.vstack([np.zeros((1, D * D)), np.cumsum(OP, axis=0)])

    scales = ((6, 18), (12, 24))
    max_off = max(ws + wl for ws, wl in scales)
    idx = np.arange(max_off, T_all)
    tr_mask = idx < T_tr
    comb = np.zeros(len(idx), dtype=np.float64)

    for ws, wl in scales:
        off = ws + wl
        m_r = (cs_z[idx] - cs_z[idx - ws]) / float(ws)
        m_l = (cs_z[idx - ws] - cs_z[idx - off]) / float(wl)
        step_z = np.sqrt(np.mean((m_r - m_l) ** 2, axis=1))

        r_r = (cs_r[idx] - cs_r[idx - ws]) / float(ws)
        r_l = (cs_r[idx - ws] - cs_r[idx - off]) / float(wl)
        step_r = np.abs(r_r - r_l)

        c_r = (cs_op[idx] - cs_op[idx - ws]) / float(ws)
        c_l = (cs_op[idx - ws] - cs_op[idx - off]) / float(wl)
        step_c = np.sqrt(np.sum((c_r - c_l) ** 2, axis=1))

        for v in (step_z, step_r, step_c):
            med = float(np.median(v[tr_mask]))
            iqr = max(float(np.quantile(v[tr_mask], 0.75) - np.quantile(v[tr_mask], 0.25)), 1e-6)
            comb += (v - med) / iqr

    v2_step = np.abs(v2_raw_all[idx] - v2_raw_all[np.maximum(0, idx - 30)])
    v2_med = float(np.median(v2_step[tr_mask]))
    v2_iqr = max(float(np.quantile(v2_step[tr_mask], 0.75) - np.quantile(v2_step[tr_mask], 0.25)), 1e-6)
    v2_z = (v2_step - v2_med) / v2_iqr

    fused = comb + v2_alpha * np.maximum(0.0, v2_z)
    ucl = float(np.quantile(fused[tr_mask], 0.995)) * mult

    fused_te = fused[idx >= T_tr]
    cp = np.zeros(len(X_te), dtype=int)
    last_ev = -999
    for k in range(len(fused_te)):
        if fused_te[k] > ucl and (k - last_ev) >= cool:
            cp[k] = 1
            last_ev = k
    return cp


def _eval_one_file(fpath: str):
    for _p in (_ASTRARIUM_BIN, _ASTRARIUM_DIR):
        if os.path.isdir(_p) and _p not in sys.path:
            sys.path.insert(0, _p)
    from astrarium_v2 import AstrariumV2

    df = pd.read_csv(fpath, sep=";", index_col="datetime", parse_dates=True)
    X_all = df.drop(["anomaly", "changepoint"], axis=1).values.astype(np.float64)
    X_tr, X_te = X_all[:400], X_all[400:]
    idx_te = df.index[400:]
    y_out = df["anomaly"].iloc[400:]
    y_cp = df["changepoint"].iloc[400:]

    mu = np.mean(X_tr, axis=0)
    sd = np.maximum(np.std(X_tr, axis=0), 1e-6)
    Z_all = (X_all - mu) / sd

    W = 60
    stride = 20
    v2 = AstrariumV2()
    b_wins = [_map_7sphere(Z_all[0:W]), _map_7sphere(Z_all[170:170 + W]), _map_7sphere(Z_all[340:340 + W])]
    v2.set_baselines({n: [w[n] for w in b_wins] for n in v2.sphere_names})

    T = len(Z_all)
    grid = list(range(W, T + 1, stride))
    if grid[-1] != T:
        grid.append(T)
    grid_s = []
    for end in grid:
        res = v2.step(_map_7sphere(Z_all[end - W:end]), label="s")
        g = res["grand_outer_shell"]
        act = list(g["spatial_topology"]["activity"].values())
        s = float(np.max(act)) + 0.35 * float(np.linalg.norm(g["hepta_geometry"]["dipole_xyz"]))
        grid_s.append(s)

    v2_raw_all = np.interp(np.arange(T), np.array(grid) - 1, grid_s)
    v2_thr = float(np.max(v2_raw_all[:400])) * 1.15
    v2_te = v2_raw_all[400:]

    pred_pure_v2 = (v2_te > v2_thr).astype(int)

    _, r_te, r_thr = _causal_dyn_residual(X_tr, X_te)
    z_r = r_te / (r_thr + 1e-8)
    pred_hybrid = ((z_r > 1.12) | ((z_r > 0.85) & (v2_te > v2_thr))).astype(int)

    cp_pred = _score_cp_v23_sense55(X_tr, X_te, v2_raw_all)

    return (
        os.path.relpath(fpath, SKAB_ROOT),
        pd.Series(pred_pure_v2, index=idx_te),
        pd.Series(pred_hybrid, index=idx_te),
        pd.Series(cp_pred, index=idx_te),
        y_out,
        y_cp,
    )


def main():
    parser = argparse.ArgumentParser(description="Official SKAB Reproducer for Chronostic Astrarium v2.3.0")
    parser.add_argument("--smoke", action="store_true", help="Run a fast 1-file smoke test (valve1/0.csv)")
    args = parser.parse_args()

    from core.metrics import chp_score

    data_dir = os.path.join(SKAB_ROOT, "data")
    all_files = sorted([
        os.path.join(root, fn)
        for root, _, files in os.walk(data_dir)
        for fn in files if fn.endswith(".csv") and "anomaly-free" not in fn
    ])
    if args.smoke:
        all_files = [os.path.join(data_dir, "valve1", "0.csv")]

    n_workers = 1 if args.smoke else min(4, os.cpu_count() or 2)
    print(f"=== Chronostic Astrarium v2.3.0 (84 Clocks) — Official SKAB Benchmark ({len(all_files)} stream(s), {n_workers} worker(s)) ===")
    t0 = time.perf_counter()
    if n_workers == 1:
        results = [_eval_one_file(f) for f in all_files]
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            results = list(ex.map(_eval_one_file, all_files))
    dt = time.perf_counter() - t0
    print(f"Completed {len(results)} stream(s) in {dt:.1f}s ({dt/len(results):.2f}s/stream)\n")

    pred_v2 = [r[1] for r in results]
    pred_hyb = [r[2] for r in results]
    pred_cp = [r[3] for r in results]
    true_out = [r[4] for r in results]
    true_cp = [r[5] for r in results]

    print("--- 1. PURE ASTRARIUM v2.3.0 (84-Clock Hepta-Sphere, Zero-Training) — OUTLIER DETECTION ---")
    chp_score(true_out, pred_v2, metric="binary")

    print("\n--- 2. ASTRARIUM v2.3.0 + CAUSAL DYNAMICAL HYBRID (Zero-Training) — OUTLIER DETECTION ---")
    chp_score(true_out, pred_hyb, metric="binary")

    print("\n--- 3. ASTRARIUM v2.3.0 + SENSE #55 COV-TENSOR (Zero-Training) — CHANGEPOINT DETECTION (60s NAB) ---")
    chp_score(true_cp, pred_cp, metric="nab", window_width="60s")
    chp_score(true_cp, pred_cp, metric="average_time", window_width="60s")


if __name__ == "__main__":
    main()
