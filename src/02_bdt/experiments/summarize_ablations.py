"""Zbiorcze porownanie wszystkich eksperymentow ablacyjnych wzgledem BDT+PID."""

import json
import sys
from pathlib import Path
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC_DIR))
from common.config import OUTPUT_DIR

TABLES_DIR = OUTPUT_DIR / "tables"

EXP_LIST = [
    ("Reference: BDT + PID", "summary_bdt_pid.json", None),
    ("Exp1: +KS0 track/ghost", "ablation_exp1_ks0_track_quality.json", None),
    ("Exp2: +Extra Bs/Ds topo", "ablation_exp2_extra_topology.json", None),
    ("Exp3: +Hyperparams/val", "ablation_exp3_hyperparams.json", None),
    ("Exp4: +Pruning (perm)", "ablation_exp4_pruning.json", None),
    ("Exp5: +5-fold CV", "ablation_exp5_5fold_cv.json", None),
    ("Exp6a: HistGBDT (sklearn)", "ablation_exp6_histgbdt.json", "histgbdt"),
    ("Exp6b: Ensemble XGB+HGB", "ablation_exp6_histgbdt.json", "ensemble_xgb_hgb"),
    ("Exp7: COMBINED winners", "ablation_exp7_combined.json", None),
]


def load_entry(fname, subkey):
    p = TABLES_DIR / fname
    if not p.exists():
        return None
    with open(p) as f:
        data = json.load(f)
    return data[subkey] if subkey is not None else data


if __name__ == "__main__":
    ref = load_entry("summary_bdt_pid.json", None)
    rows = []

    for label, fname, subkey in EXP_LIST:
        data = load_entry(fname, subkey)
        if data is None:
            continue
        for trk in ("DD", "LL"):
            m = data[trk]
            r = ref[trk]
            rows.append(
                {
                    "track": trk,
                    "experiment": label,
                    "auc": m["oof_auc"],
                    "d_auc": m["oof_auc"] - r["oof_auc"],
                    "eff98": m["eff_at_98_rej"],
                    "eff99": m["eff_at_99_rej"],
                    "d_eff99": m["eff_at_99_rej"] - r["eff_at_99_rej"],
                    "eff995": m["eff_at_995_rej"],
                    "d_eff995": m["eff_at_995_rej"] - r["eff_at_995_rej"],
                    "r_bm": m["r_bm_bdt"],
                }
            )

    df = pd.DataFrame(rows)
    df.to_csv(TABLES_DIR / "ablation_summary.csv", index=False)

    for trk in ("DD", "LL"):
        sub = df[df["track"] == trk]
        print(f"\n==================== ABLATION SUMMARY: {trk} ====================")
        print(
            f"{'EXPERIMENT':<26} | {'OOF AUC':>8} | {'dAUC':>8} | "
            f"{'@98%':>7} | {'@99%':>7} | {'d@99%':>7} | {'@99.5%':>7} | {'d@99.5':>7} | {'r(B_M)':>7}"
        )
        print("-" * 108)
        for _, row in sub.iterrows():
            print(
                f"{row['experiment']:<26} | {row['auc']:>8.4f} | {row['d_auc']:>+8.4f} | "
                f"{row['eff98']:>6.2f}% | {row['eff99']:>6.2f}% | {row['d_eff99']:>+6.2f} | "
                f"{row['eff995']:>6.2f}% | {row['d_eff995']:>+6.2f} | {row['r_bm']:>7.4f}"
            )
