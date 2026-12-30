"""Finalny, najlepszy model BDT: 5-fold CV (EVENTNUMBER % 5) + 44 cechy + Ensemble (XGBoost + HistGBDT) w przestrzeni logitow.

Laczy wszystkie zwycieskie usprawnienia z testow ablacyjnych (exp1-exp6):
  1. 25 cech bazowych + 8 cech PID (PID_CUSTOM + PROBNN_P, bez surowego PID_K na pionach)
  2. exp1: 4 cechy jakosci sladow i ghost probability pionow z KS0 (kluczowe dla DD)
  3. exp2: 7 brakujacych cech topologicznych Bs i Ds (B_LOG_OWNPVVDRHO, log_D_OWNPV_IPCHI2/FDCHI2, MIN_LOG_IPCHI2, DOCA)
  4. exp5: 5-fold CV po EVENTNUMBER % 5 (80% danych treningowych na fold, 100% OOF, zero przeuczenia)
  5. exp6 + exp7: polaczenie dwoch roznych rodzin drzew (XGBoost depth=3, 800 drzew + HistGradientBoosting)
     poprzez usrednianie w przestrzeni surowych logitow (bez wysycania sigmoidy na ogonach 99%+).
  6. Zero podgladania zbioru testowego przy early stoppingu (XGBoost ma stala liczbe 800 drzew,
     HistGBDT uzywa wewnetrznego 10% zbioru walidacyjnego z X_tr).
"""

import json
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from xgboost import XGBClassifier

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(SRC_DIR / "02_bdt"))
sys.path.insert(0, str(SRC_DIR / "02_bdt" / "experiments"))

from common.config import BDT_TRACK_CONFIGS as TRACK_CONFIGS, MODELS_DIR, OUTPUT_DIR, PLOTS_DIR
from common.features import get_feature_cols
from common.bdt_diagnostics import (
    BKG_BM_MIN,
    compute_feature_rankings,
    evaluate_oof_metrics,
    plot_diagnostics,
    plot_feature_rankings,
    plot_fom_scan,
    plot_mass_sculpting,
    print_feature_rankings,
)
from exp7_combined import load_combined

FINAL_PLOTS_DIR = PLOTS_DIR / "bdt_final"
FINAL_MODELS_DIR = MODELS_DIR / "final"
TABLES_DIR = OUTPUT_DIR / "tables"
N_FOLDS = 5


def train_final():
    FINAL_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    FINAL_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    summary = {}
    for track in ("DD", "LL"):
        print(f"\n==================== [FINAL ENSEMBLE BDT] TRACK: {track} ====================")
        cfg = TRACK_CONFIGS[track]
        parts = []
        for parity in ("even", "odd"):
            parts.append(load_combined(cfg[parity]["sig"], 1))
            parts.append(load_combined(cfg[parity]["bkg"], 0, bkg_bm_min=BKG_BM_MIN))
        df_all = pd.concat(parts, ignore_index=True)
        feat_cols = [c for c in get_feature_cols(df_all) if c != "fold_id"]

        print(
            f"[{track}] features={len(feat_cols)} | total sig={(df_all['target']==1).sum()}, "
            f"bkg={(df_all['target']==0).sum()} | 5-fold (EVENTNUMBER % 5)"
        )

        oof_xgb_parts, oof_hgb_parts, oof_ens_parts = [], [], []
        fold_stats = []
        xgb_models_eval = []

        for k in range(N_FOLDS):
            df_tr = df_all[df_all["fold_id"] != k]
            df_te = df_all[df_all["fold_id"] == k]
            X_tr, y_tr = df_tr[feat_cols], df_tr["target"].values
            X_te, y_te = df_te[feat_cols], df_te["target"].values

            spw = (y_tr == 0).sum() / (y_tr == 1).sum()
            sw = np.where(y_tr == 1, spw, 1.0)

            # 1. XGBoost (depth=3, 800 drzew — bez podgladania X_te!)
            xgb = XGBClassifier(
                n_estimators=800,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=25,
                reg_lambda=8.0,
                scale_pos_weight=spw,
                eval_metric="logloss",
                random_state=42 + k,
                n_jobs=-1,
            )
            xgb.fit(X_tr, y_tr, verbose=False)

            # 2. HistGradientBoostingClassifier (wewnetrzna walidacja 10% z X_tr)
            hgb = HistGradientBoostingClassifier(
                max_iter=700,
                learning_rate=0.04,
                max_leaf_nodes=15,
                min_samples_leaf=40,
                l2_regularization=8.0,
                early_stopping=True,
                validation_fraction=0.10,
                n_iter_no_change=35,
                random_state=42 + k,
            )
            hgb.fit(X_tr, y_tr, sample_weight=sw)

            # Surowe marginesy (logity) i prawdopodobienstwa
            m_tr_xgb = xgb.predict(X_tr, output_margin=True)
            m_te_xgb = xgb.predict(X_te, output_margin=True)
            m_tr_hgb = hgb.decision_function(X_tr)
            m_te_hgb = hgb.decision_function(X_te)

            m_tr_ens = 0.5 * m_tr_xgb + 0.5 * m_tr_hgb
            m_te_ens = 0.5 * m_te_xgb + 0.5 * m_te_hgb
            p_tr_ens = expit(np.clip(m_tr_ens, -30.0, 30.0))
            p_te_ens = expit(np.clip(m_te_ens, -30.0, 30.0))

            p_te_xgb = expit(np.clip(m_te_xgb, -30.0, 30.0))
            p_te_hgb = expit(np.clip(m_te_hgb, -30.0, 30.0))

            tag = f"{track}_fold{k}"
            auc_tr, auc_te, ks_s, ks_b = plot_diagnostics(
                y_tr,
                p_tr_ens,
                m_tr_ens,
                y_te,
                p_te_ens,
                m_te_ens,
                feat_cols,
                xgb.feature_importances_,
                f"FINAL_{tag}",
                FINAL_PLOTS_DIR / f"diag_{tag}.png",
            )

            xgb.save_model(str(FINAL_MODELS_DIR / f"xgb_{tag}.json"))
            joblib.dump(hgb, FINAL_MODELS_DIR / f"hgb_{tag}.joblib")

            fold_stats.append(
                {
                    "fold": tag,
                    "xgb_trees": 800,
                    "hgb_iters": int(hgb.n_iter_),
                    "auc_tr": float(auc_tr),
                    "auc_te": float(auc_te),
                    "ks_sig": float(ks_s),
                    "ks_bkg": float(ks_b),
                }
            )
            xgb_models_eval.append((xgb, X_te, y_te))

            base_cols = {"B_M": df_te["B_M"].values, "D_M": df_te["D_M"].values, "target": y_te}
            oof_xgb_parts.append(pd.DataFrame({**base_cols, "bdt_score": p_te_xgb}))
            oof_hgb_parts.append(pd.DataFrame({**base_cols, "bdt_score": p_te_hgb}))
            oof_ens_parts.append(
                pd.DataFrame({**base_cols, "bdt_score": p_te_ens, "bdt_logit": m_te_ens})
            )

        df_oof_xgb = pd.concat(oof_xgb_parts, ignore_index=True)
        df_oof_hgb = pd.concat(oof_hgb_parts, ignore_index=True)
        df_oof_ens = pd.concat(oof_ens_parts, ignore_index=True)

        # Zapis pelnych predykcji OOF finalnego modelu pod wykresy zbiorcze
        df_oof_ens.to_parquet(TABLES_DIR / f"oof_final_{track}.parquet", index=False) if False else df_oof_ens.to_csv(
            TABLES_DIR / f"oof_final_{track}.csv", index=False
        )

        r_bm = plot_mass_sculpting(df_oof_ens, track, FINAL_PLOTS_DIR / f"sculpting_{track}.png")
        fom = plot_fom_scan(df_oof_ens, track, FINAL_PLOTS_DIR / f"fom_{track}.png")

        m_ens = evaluate_oof_metrics(df_oof_ens)
        m_xgb = evaluate_oof_metrics(df_oof_xgb)
        m_hgb = evaluate_oof_metrics(df_oof_hgb)
        m_ens.update(
            {
                "n_features": len(feat_cols),
                "features": feat_cols,
                "r_bm_bdt": r_bm,
                "fom": fom,
                "folds": fold_stats,
                "components": {
                    "xgb_5fold_44f": m_xgb,
                    "hgb_5fold_44f": m_hgb,
                },
            }
        )
        summary[track] = m_ens

        # 4-metryczny ranking cech dla finalnego zestawu (na 3 foldach dla dobrej statystyki)
        rank_df = compute_feature_rankings(xgb_models_eval[:3], df_all, feat_cols, n_repeats=3)
        print_feature_rankings(rank_df, f"{track} FINAL (44 features)", top_n=18)
        rank_df.to_csv(TABLES_DIR / f"rankings_bdt_final_{track}.csv", index=False)
        plot_feature_rankings(
            rank_df,
            FINAL_PLOTS_DIR / f"feature_ranking_{track}.png",
            f"Feature Ranking — Final BDT ({track}, 44 features)",
        )

    with open(TABLES_DIR / "summary_bdt_final.json", "w") as fout:
        json.dump(summary, fout, indent=2)

    print("\n" + "=" * 98)
    print(f"{'FINAL MODEL SUMMARY (5-fold, 44 features, Logit Ensemble XGB+HGB)':^98}")
    print("=" * 98)
    for trk, m in summary.items():
        ks_s_vals = [x["ks_sig"] for x in m["folds"]]
        ks_b_vals = [x["ks_bkg"] for x in m["folds"]]
        mx = m["components"]["xgb_5fold_44f"]
        mh = m["components"]["hgb_5fold_44f"]
        print(f"\n[{trk}]")
        print(f"  XGBoost alone  : AUC={mx['oof_auc']:.4f} | @98%={mx['eff_at_98_rej']:.2f}% | @99%={mx['eff_at_99_rej']:.2f}% | @99.5%={mx['eff_at_995_rej']:.2f}%")
        print(f"  HistGBDT alone : AUC={mh['oof_auc']:.4f} | @98%={mh['eff_at_98_rej']:.2f}% | @99%={mh['eff_at_99_rej']:.2f}% | @99.5%={mh['eff_at_995_rej']:.2f}%")
        print(f"  LOGIT ENSEMBLE : AUC={m['oof_auc']:.4f} | @98%={m['eff_at_98_rej']:.2f}% | @99%={m['eff_at_99_rej']:.2f}% | @99.5%={m['eff_at_995_rej']:.2f}% | r(B_M)={m['r_bm_bdt']:.4f}")
        print(f"  KS_SIG folds   : {[round(v, 3) for v in ks_s_vals]} | KS_BKG folds: {[round(v, 3) for v in ks_b_vals]}")
    print("=" * 98)


if __name__ == "__main__":
    train_final()
