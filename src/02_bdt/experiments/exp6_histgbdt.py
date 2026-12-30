"""Eksperyment 6: TYLKO zmiana rodziny modelu na HistGradientBoostingClassifier (LightGBM-style w sklearn).

Punkt odniesienia: train_bdt_pid.py (te same 33 cechy, ten sam 2-fold even/odd).
Porownuje tez prosty ensemble 50/50 z zapisanym modelem XGBoost (outputs/models/pid/).
"""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from xgboost import XGBClassifier

SRC_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(SRC_DIR / "02_bdt"))

from common.config import BDT_TRACK_CONFIGS as TRACK_CONFIGS, MODELS_DIR, OUTPUT_DIR, PLOTS_DIR
from common.features import get_feature_cols
from common.bdt_diagnostics import (
    BKG_BM_MIN,
    evaluate_oof_metrics,
    plot_fom_scan,
    plot_mass_sculpting,
)
from train_bdt_pid import load_with_pid

EXP_NAME = "exp6_histgbdt"
EXP_PLOTS_DIR = PLOTS_DIR / "ablation" / EXP_NAME
TABLES_DIR = OUTPUT_DIR / "tables"


def run():
    EXP_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    results = {"histgbdt": {}, "ensemble_xgb_hgb": {}}
    for track in ("DD", "LL"):
        cfg = TRACK_CONFIGS[track]
        df_even = pd.concat(
            [load_with_pid(cfg["even"]["sig"], 1), load_with_pid(cfg["even"]["bkg"], 0, bkg_bm_min=BKG_BM_MIN)],
            ignore_index=True,
        )
        df_odd = pd.concat(
            [load_with_pid(cfg["odd"]["sig"], 1), load_with_pid(cfg["odd"]["bkg"], 0, bkg_bm_min=BKG_BM_MIN)],
            ignore_index=True,
        )
        feat_cols = get_feature_cols(df_even)

        oof_hgb, oof_ens = [], []
        for tag, df_tr, df_te in [(f"{track}_even_model", df_even, df_odd), (f"{track}_odd_model", df_odd, df_even)]:
            X_tr, y_tr = df_tr[feat_cols], df_tr["target"].values
            X_te, y_te = df_te[feat_cols], df_te["target"].values
            spw = (y_tr == 0).sum() / (y_tr == 1).sum()
            sw = np.where(y_tr == 1, spw, 1.0)

            hgb = HistGradientBoostingClassifier(
                max_iter=500,
                learning_rate=0.05,
                max_leaf_nodes=15,
                min_samples_leaf=40,
                l2_regularization=5.0,
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=30,
                random_state=42,
            )
            hgb.fit(X_tr, y_tr, sample_weight=sw)
            p_hgb = hgb.predict_proba(X_te)[:, 1]
            oof_hgb.append(pd.DataFrame({"B_M": df_te["B_M"], "target": y_te, "bdt_score": p_hgb}))

            # Ensemble 50/50 z istniejacego XGBoost (train_bdt_pid.py)
            xgb = XGBClassifier()
            xgb.load_model(str(MODELS_DIR / "pid" / f"{tag}.json"))
            p_xgb = xgb.predict_proba(X_te)[:, 1]
            oof_ens.append(pd.DataFrame({"B_M": df_te["B_M"], "target": y_te, "bdt_score": 0.5 * (p_hgb + p_xgb)}))

        for key, parts in [("histgbdt", oof_hgb), ("ensemble_xgb_hgb", oof_ens)]:
            df_oof = pd.concat(parts, ignore_index=True)
            r_bm = plot_mass_sculpting(df_oof, track, EXP_PLOTS_DIR / f"sculpting_{key}_{track}.png")
            fom = plot_fom_scan(df_oof, track, EXP_PLOTS_DIR / f"fom_{key}_{track}.png")
            m = evaluate_oof_metrics(df_oof)
            m.update({"n_features": len(feat_cols), "r_bm_bdt": r_bm, "fom": fom})
            results[key][track] = m

    with open(TABLES_DIR / f"ablation_{EXP_NAME}.json", "w") as f:
        json.dump(results, f, indent=2)

    for key in ("histgbdt", "ensemble_xgb_hgb"):
        print(f"\n=== {EXP_NAME} ({key}) ===")
        for trk, m in results[key].items():
            print(f"  [{trk}] AUC={m['oof_auc']:.4f} | @98%={m['eff_at_98_rej']:.2f}% | @99%={m['eff_at_99_rej']:.2f}% | @99.5%={m['eff_at_995_rej']:.2f}% | r(B_M)={m['r_bm_bdt']:.4f}")


if __name__ == "__main__":
    run()
