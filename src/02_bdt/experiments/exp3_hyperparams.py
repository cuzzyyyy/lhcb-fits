"""Eksperyment 3: TYLKO tuning hiperparametrow XGBoost i czysty split walidacyjny.

Punkt odniesienia: train_bdt_pid.py (te same 33 cechy, ten sam 2-fold even/odd).
Zmiany:
  - n_estimators: 400 -> 1500 (poprzednio kazdy model dobijal do sufitu 399!)
  - learning_rate: 0.05 -> 0.03
  - max_depth: 3 -> 4 (lapanie silniejszych interakcji 3-4 zmiennych)
  - mocniejsza regularyzacja: min_child_weight=30, reg_alpha=1.0, reg_lambda=10.0
  - early_stopping na wydzielonym 15% zbiorze walidacyjnym z X_tr (zero podgladania X_te!)
"""

import json
import sys
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

SRC_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(SRC_DIR / "02_bdt"))

from common.config import BDT_TRACK_CONFIGS as TRACK_CONFIGS, MODELS_DIR, OUTPUT_DIR, PLOTS_DIR
from common.features import get_feature_cols
from common.bdt_diagnostics import (
    BKG_BM_MIN,
    evaluate_oof_metrics,
    plot_diagnostics,
    plot_fom_scan,
    plot_mass_sculpting,
)
from train_bdt_pid import load_with_pid

EXP_NAME = "exp3_hyperparams"
EXP_PLOTS_DIR = PLOTS_DIR / "ablation" / EXP_NAME
EXP_MODELS_DIR = MODELS_DIR / "ablation" / EXP_NAME
TABLES_DIR = OUTPUT_DIR / "tables"


def run():
    EXP_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    EXP_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    results = {}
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

        oof_parts, fold_stats = [], []
        for tag, df_tr, df_te in [(f"{track}_even", df_even, df_odd), (f"{track}_odd", df_odd, df_even)]:
            X_tr_full, y_tr_full = df_tr[feat_cols], df_tr["target"].values
            X_te, y_te = df_te[feat_cols], df_te["target"].values

            # Czysty 15% split walidacyjny z X_tr do early_stopping (bez podgladania X_te)
            X_fit, X_val, y_fit, y_val = train_test_split(
                X_tr_full, y_tr_full, test_size=0.15, stratify=y_tr_full, random_state=42
            )
            spw = (y_fit == 0).sum() / (y_fit == 1).sum()

            model = XGBClassifier(
                n_estimators=1500,
                max_depth=4,
                learning_rate=0.03,
                subsample=0.8,
                colsample_bytree=0.75,
                min_child_weight=30,
                reg_alpha=1.0,
                reg_lambda=10.0,
                scale_pos_weight=spw,
                eval_metric="logloss",
                early_stopping_rounds=50,
                random_state=42,
                n_jobs=-1,
            )
            model.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)

            p_tr, p_te = model.predict_proba(X_fit)[:, 1], model.predict_proba(X_te)[:, 1]
            m_tr, m_te = model.predict(X_fit, output_margin=True), model.predict(X_te, output_margin=True)
            auc_tr, auc_te, ks_s, ks_b = plot_diagnostics(
                y_fit, p_tr, m_tr, y_te, p_te, m_te, feat_cols, model.feature_importances_,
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
        trees = [x["trees"] for x in m["folds"]]
        ks_min = min(x["ks_sig"] for x in m["folds"])
        print(f"  [{trk}] trees={trees} | AUC={m['oof_auc']:.4f} | @98%={m['eff_at_98_rej']:.2f}% | @99%={m['eff_at_99_rej']:.2f}% | @99.5%={m['eff_at_995_rej']:.2f}% | r(B_M)={m['r_bm_bdt']:.4f} | min_KS_sig={ks_min:.3f}")


if __name__ == "__main__":
    run()
