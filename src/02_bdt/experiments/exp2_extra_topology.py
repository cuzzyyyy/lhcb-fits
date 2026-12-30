"""Eksperyment 2: TYLKO dodanie brakujacych zmiennych topologicznych Bs i Ds.

Punkt odniesienia: train_bdt_pid.py (33 cechy, 2-fold even/odd, identyczne hiperparametry XGBoost).
Dodane cechy (7):
  - B_LOG_OWNPVVDRHO
  - log_D_OWNPV_IPCHI2
  - log_D_OWNPV_FDCHI2
  - MIN_LOG_IPCHI2
  - MIN_3_PIONS_LOG_IPCHI2
  - log_B_MINDOCA
  - log_D_MAXDOCA
"""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import uproot
from xgboost import XGBClassifier

SRC_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(SRC_DIR / "02_bdt"))

from common.config import BDT_TRACK_CONFIGS as TRACK_CONFIGS, MODELS_DIR, OUTPUT_DIR, PLOTS_DIR
from common.features import get_feature_cols, safe_log
from common.bdt_diagnostics import (
    BKG_BM_MIN,
    evaluate_oof_metrics,
    plot_diagnostics,
    plot_fom_scan,
    plot_mass_sculpting,
)
from train_bdt_pid import load_with_pid

EXP_NAME = "exp2_extra_topology"
EXP_PLOTS_DIR = PLOTS_DIR / "ablation" / EXP_NAME
EXP_MODELS_DIR = MODELS_DIR / "ablation" / EXP_NAME
TABLES_DIR = OUTPUT_DIR / "tables"

EXTRA_BRANCHES = [
    "B_LOG_OWNPVVDRHO",
    "D_OWNPV_IPCHI2",
    "D_OWNPV_FDCHI2",
    "MIN_LOG_IPCHI2",
    "MIN_3_PIONS_LOG_IPCHI2",
    "B_MINDOCA",
    "D_MAXDOCA",
]


def load_exp2(file_path, label, tree_name="DecayTree", bkg_bm_min=None):
    df = load_with_pid(file_path, label=label, tree_name=tree_name, bkg_bm_min=bkg_bm_min)
    with uproot.open(str(Path(file_path))) as f:
        tree = f[tree_name]
        need = ["B_M"] + EXTRA_BRANCHES if (label == 0 and bkg_bm_min is not None) else EXTRA_BRANCHES
        ex = tree.arrays(need, library="pd")
    if label == 0 and bkg_bm_min is not None:
        ex = ex[ex["B_M"] >= bkg_bm_min].reset_index(drop=True)

    df["B_LOG_OWNPVVDRHO"] = ex["B_LOG_OWNPVVDRHO"].astype(np.float64)
    df["log_D_OWNPV_IPCHI2"] = safe_log(ex["D_OWNPV_IPCHI2"])
    df["log_D_OWNPV_FDCHI2"] = safe_log(ex["D_OWNPV_FDCHI2"])
    df["MIN_LOG_IPCHI2"] = ex["MIN_LOG_IPCHI2"].astype(np.float64)
    df["MIN_3_PIONS_LOG_IPCHI2"] = ex["MIN_3_PIONS_LOG_IPCHI2"].astype(np.float64)
    df["log_B_MINDOCA"] = safe_log(ex["B_MINDOCA"])
    df["log_D_MAXDOCA"] = safe_log(ex["D_MAXDOCA"])
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    return df


def run():
    EXP_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    EXP_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    results = {}
    for track in ("DD", "LL"):
        cfg = TRACK_CONFIGS[track]
        df_even = pd.concat(
            [load_exp2(cfg["even"]["sig"], 1), load_exp2(cfg["even"]["bkg"], 0, bkg_bm_min=BKG_BM_MIN)],
            ignore_index=True,
        )
        df_odd = pd.concat(
            [load_exp2(cfg["odd"]["sig"], 1), load_exp2(cfg["odd"]["bkg"], 0, bkg_bm_min=BKG_BM_MIN)],
            ignore_index=True,
        )
        feat_cols = get_feature_cols(df_even)

        oof_parts, fold_stats = [], []
        for tag, df_tr, df_te in [(f"{track}_even", df_even, df_odd), (f"{track}_odd", df_odd, df_even)]:
            X_tr, y_tr = df_tr[feat_cols], df_tr["target"].values
            X_te, y_te = df_te[feat_cols], df_te["target"].values
            spw = (y_tr == 0).sum() / (y_tr == 1).sum()
            model = XGBClassifier(
                n_estimators=400, max_depth=3, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8, min_child_weight=20,
                reg_lambda=5.0, scale_pos_weight=spw, eval_metric="logloss",
                early_stopping_rounds=30, random_state=42, n_jobs=-1,
            )
            model.fit(X_tr, y_tr, eval_set=[(X_te, y_te)], verbose=False)
            p_tr, p_te = model.predict_proba(X_tr)[:, 1], model.predict_proba(X_te)[:, 1]
            m_tr, m_te = model.predict(X_tr, output_margin=True), model.predict(X_te, output_margin=True)
            auc_tr, auc_te, ks_s, ks_b = plot_diagnostics(
                y_tr, p_tr, m_tr, y_te, p_te, m_te, feat_cols, model.feature_importances_,
                tag, EXP_PLOTS_DIR / f"diag_{tag}.png",
            )
            model.save_model(str(EXP_MODELS_DIR / f"{tag}_model.json"))
            fold_stats.append({"fold": tag, "trees": int(model.best_iteration), "auc_tr": float(auc_tr), "auc_te": float(auc_te), "ks_sig": float(ks_s), "ks_bkg": float(ks_b)})
            oof_parts.append(pd.DataFrame({"B_M": df_te["B_M"], "target": y_te, "bdt_score": p_te}))

        df_oof = pd.concat(oof_parts, ignore_index=True)
        r_bm = plot_mass_sculpting(df_oof, track, EXP_PLOTS_DIR / f"sculpting_{track}.png")
        fom = plot_fom_scan(df_oof, track, EXP_PLOTS_DIR / f"fom_{track}.png")
        m = evaluate_oof_metrics(df_oof)
        m.update({"n_features": len(feat_cols), "r_bm_bdt": r_bm, "fom": fom, "folds": fold_stats})
        results[track] = m

    with open(TABLES_DIR / f"ablation_{EXP_NAME}.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n=== {EXP_NAME} ===")
    for trk, m in results.items():
        ks_min = min(x["ks_sig"] for x in m["folds"])
        print(f"  [{trk}] n_feat={m['n_features']} | AUC={m['oof_auc']:.4f} | @98%={m['eff_at_98_rej']:.2f}% | @99%={m['eff_at_99_rej']:.2f}% | @99.5%={m['eff_at_995_rej']:.2f}% | r(B_M)={m['r_bm_bdt']:.4f} | min_KS_sig={ks_min:.3f}")


if __name__ == "__main__":
    run()
