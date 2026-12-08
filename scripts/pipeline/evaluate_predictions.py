"""Unified evaluator for standardized (trip_id, y_true_s, y_pred_s) TTE predictions."""
import argparse
import csv
import json
import os
from typing import Dict, Optional, Tuple

import numpy as np


def load_predictions(path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load trip_id, y_true_s, y_pred_s from CSV and verify unique trip_ids."""
    trip_ids = []
    y_true = []
    y_pred = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            trip_ids.append(int(row["trip_id"]))
            y_true.append(float(row["y_true_s"]))
            y_pred.append(float(row["y_pred_s"]))
    ids_arr = np.asarray(trip_ids, dtype=np.int64)
    yt_arr = np.asarray(y_true, dtype=np.float64)
    yp_arr = np.asarray(y_pred, dtype=np.float64)
    if len(ids_arr) == 0:
        raise ValueError(f"No predictions found in {path}")
    if len(np.unique(ids_arr)) != len(ids_arr):
        raise ValueError(f"Duplicate trip_id values detected in {path}")
    if not (np.all(np.isfinite(yt_arr)) and np.all(np.isfinite(yp_arr))):
        raise ValueError(f"Non-finite values detected in {path}")
    order = np.argsort(ids_arr)
    return ids_arr[order], yt_arr[order], yp_arr[order]


def compute_metrics(yt: np.ndarray, yp: np.ndarray) -> Dict[str, float]:
    err = yp - yt
    abs_err = np.abs(err)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mape_pct = float(100.0 * np.mean(abs_err / np.maximum(np.abs(yt), 1e-6)))
    medae = float(np.median(abs_err))
    return {"MAE_s": mae, "RMSE_s": rmse, "MAPE_pct": mape_pct, "MedAE_s": medae}


def bootstrap_ci(yt: np.ndarray, yp: np.ndarray, n_boot: int, seed: int) -> Dict[str, list]:
    rng = np.random.default_rng(seed)
    n = len(yt)
    err2 = (yp - yt) ** 2
    abs_err = np.abs(yp - yt)
    ape = 100.0 * abs_err / np.maximum(np.abs(yt), 1e-6)
    maes = np.empty(n_boot, dtype=np.float64)
    rmses = np.empty(n_boot, dtype=np.float64)
    mapes = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        maes[b] = np.mean(abs_err[idx])
        rmses[b] = np.sqrt(np.mean(err2[idx]))
        mapes[b] = np.mean(ape[idx])
    return {
        "MAE_s_ci95": [float(np.percentile(maes, 2.5)), float(np.percentile(maes, 97.5))],
        "RMSE_s_ci95": [float(np.percentile(rmses, 2.5)), float(np.percentile(rmses, 97.5))],
        "MAPE_pct_ci95": [float(np.percentile(mapes, 2.5)), float(np.percentile(mapes, 97.5))],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pred", required=True, help="Path to predictions_test.csv")
    parser.add_argument("--canonical", default=None, help="Optional path to canonical_ids.npz")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--baseline", default=None, help="Optional baseline predictions_test.csv for paired delta test")
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args()

    ids, yt, yp = load_predictions(args.pred)
    report: Dict[str, object] = {
        "pred_file": args.pred,
        "n_trips": int(len(ids)),
    }

    if args.canonical:
        canon_ids = np.load(args.canonical)[args.split].astype(np.int64)
        canon_set = set(canon_ids.tolist())
        pred_set = set(ids.tolist())
        extra = pred_set - canon_set
        missing = canon_set - pred_set
        report["canonical_n"] = int(len(canon_ids))
        report["coverage"] = float(len(pred_set & canon_set) / max(len(canon_ids), 1))
        report["n_missing"] = int(len(missing))
        report["n_extra"] = int(len(extra))

    metrics = compute_metrics(yt, yp)
    report.update(metrics)
    if args.n_boot > 0:
        report.update(bootstrap_ci(yt, yp, args.n_boot, args.seed))

    if args.baseline:
        from scipy.stats import wilcoxon

        b_ids, b_yt, b_yp = load_predictions(args.baseline)
        common_ids, i_cur, i_base = np.intersect1d(ids, b_ids, return_indices=True)
        if len(common_ids) == 0:
            raise ValueError("No overlapping trip_ids between --pred and --baseline")
        if not np.allclose(yt[i_cur], b_yt[i_base], atol=1e-2):
            raise ValueError("y_true_s mismatch on common trip_ids between --pred and --baseline")

        cur_m = compute_metrics(yt[i_cur], yp[i_cur])
        base_m = compute_metrics(b_yt[i_base], b_yp[i_base])
        ae_cur = np.abs(yp[i_cur] - yt[i_cur])
        ae_base = np.abs(b_yp[i_base] - b_yt[i_base])
        diff_ae = ae_cur - ae_base
        stat, pval = wilcoxon(diff_ae) if np.any(diff_ae != 0) else (0.0, 1.0)
        rng = np.random.default_rng(args.seed)
        boot_delta = np.empty(max(args.n_boot, 1), dtype=np.float64)
        for b in range(max(args.n_boot, 1)):
            idx = rng.integers(0, len(common_ids), size=len(common_ids))
            boot_delta[b] = np.mean(diff_ae[idx])

        report["paired_vs_baseline"] = {
            "baseline_file": args.baseline,
            "n_common": int(len(common_ids)),
            "delta_MAE_s": float(cur_m["MAE_s"] - base_m["MAE_s"]),
            "delta_RMSE_s": float(cur_m["RMSE_s"] - base_m["RMSE_s"]),
            "delta_MAPE_pct": float(cur_m["MAPE_pct"] - base_m["MAPE_pct"]),
            "delta_MAE_ci95": [float(np.percentile(boot_delta, 2.5)), float(np.percentile(boot_delta, 97.5))],
            "wilcoxon_stat": float(stat),
            "wilcoxon_p": float(pval),
        }

    print(json.dumps(report, indent=2))
    if args.out_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()
