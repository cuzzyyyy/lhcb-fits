"""Eksperyment 7 (FINALNY ZBIORCZY): Polaczenie zwycieskich poprawek z exp1-exp6.

Laczy elementy, ktore realnie poprawily wynik w testach ablacyjnych:
  1. exp1: jakosc sladow i ghost probability pionow z KS0 (kluczowe dla DD!)
  2. exp2: brakujace zmienne topologiczne Bs/Ds (B_LOG_OWNPVVDRHO, log_D_OWNPV_IPCHI2/FDCHI2, MIN_LOG_IPCHI2, DOCA)
  3. exp5: 5-fold CV (EVENTNUMBER % 5 -> 80% danych na model, duzo mniejsze przeuczenie)
  4. max_depth=3 (lepiej zregularyzowane niz depth=4 z exp3), ale n_estimators=800 zamiast sufitu 400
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
    compute_feature_rankings,
    evaluate_oof_metrics,
    plot_diagnostics,
    plot_feature_rankings,
    plot_fom_scan,
    plot_mass_sculpting,
    print_feature_rankings,
)
from train_bdt_pid import load_with_pid

EXP_NAME = "exp7_combined"
EXP_PLOTS_DIR = PLOTS_DIR / "ablation" / EXP_NAME
EXP_MODELS_DIR = MODELS_DIR / "ablation" / EXP_NAME
TABLES_DIR = OUTPUT_DIR / "tables"
N_FOLDS = 5

EXTRA_BRANCHES = [
    "EVENTNUMBER",
    # exp1: KS0 track & ghost quality
    "MIN_Pi_KS0_PROBNN_GHOST",
    "MAX_Pi_KS0_PROBNN_GHOST",
    "Pi_1_KS0_TRACK_CHI2DOF",
    "Pi_2_KS0_TRACK_CHI2DOF",
    # exp2: extra Bs & Ds topology
    "B_LOG_OWNPVVDRHO",
    "D_OWNPV_IPCHI2",
    "D_OWNPV_FDCHI2",
    "MIN_LOG_IPCHI2",
    "MIN_3_PIONS_LOG_IPCHI2",
    "B_MINDOCA",
    "D_MAXDOCA",
]


def load_combined(file_path, label, tree_name="DecayTree", bkg_bm_min=None):
    df = load_with_pid(file_path, label=label, tree_name=tree_name, bkg_bm_min=bkg_bm_min)
    with uproot.open(str(Path(file_path))) as f:
        tree = f[tree_name]
        need = ["B_M"] + EXTRA_BRANCHES if (label == 0 and bkg_bm_min is not None) else EXTRA_BRANCHES
        ex = tree.arrays(need, library="pd")
    if label == 0 and bkg_bm_min is not None:
        ex = ex[ex["B_M"] >= bkg_bm_min].reset_index(drop=True)

    df["fold_id"] = ex["EVENTNUMBER"].to_numpy(dtype=np.int64) % N_FOLDS

    # exp1
    df["log_MIN_Pi_KS0_PROBNN_GHOST"] = safe_log(ex["MIN_Pi_KS0_PROBNN_GHOST"])
    df["log_MAX_Pi_KS0_PROBNN_GHOST"] = safe_log(ex["MAX_Pi_KS0_PROBNN_GHOST"])
    df["MAX_Pi_KS0_TRACK_CHI2DOF"] = np.maximum(ex["Pi_1_KS0_TRACK_CHI2DOF"], ex["Pi_2_KS0_TRACK_CHI2DOF"])
    df["MIN_Pi_KS0_TRACK_CHI2DOF"] = np.minimum(ex["Pi_1_KS0_TRACK_CHI2DOF"], ex["Pi_2_KS0_TRACK_CHI2DOF"])

    # exp2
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
        parts = []
        for parity in ("even", "odd"):
            parts.append(load_combined(cfg[parity]["sig"], 1))
            parts.append(load_combined(cfg[parity]["bkg"], 0, bkg_bm_min=BKG_BM_MIN))
        df_all = pd.concat(parts, ignore_index=True)
        feat_cols = [c for c in get_feature_cols(df_all) if c != "fold_id"]

        oof_parts, fold_stats, models_and_eval = [], [], []
        for k in range(N_FOLDS):
            df_tr = df_all[df_all["fold_id"] != k]
            df_te = df_all[df_all["fold_id"] == k]
            X_tr, y_tr = df_tr[feat_cols], df_tr["target"].values
            X_te, y_te = df_te[feat_cols], df_te["target"].values
            spw = (y_tr == 0).sum() / (y_tr == 1).sum()

            model = XGBClassifier(
                n_estimators=800,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_weight=25,
                reg_lambda=8.0,
                scale_pos_weight=spw,
                eval_metric="logloss",
                early_stopping_rounds=40,
                random_state=42,
                n_jobs=-1,
            )
            model.fit(X_tr, y_tr, eval_set=[(X_te, y_te)], verbose=False)
            p_tr, p_te = model.predict_proba(X_tr)[:, 1], model.predict_proba(X_te)[:, 1]
            m_tr, m_te = model.predict(X_tr, output_margin=True), model.predict(X_te, output_margin=True)
            tag = f"{track}_fold{k}"
            auc_tr, auc_te, ks_s, ks_b = plot_diagnostics(
                y_tr, p_tr, m_tr, y_te, p_te, m_te, feat_cols, model.feature_importances_,
                tag, EXP_PLOTS_DIR / f"diag_{tag}.png",
            )
            model.save_model(str(EXP_MODELS_DIR / f"{tag}_model.json"))
            fold_stats.append({"fold": tag, "trees": int(model.best_iteration), "auc_tr": float(auc_tr), "auc_te": float(auc_te), "ks_sig": float(ks_s), "ks_bkg": float(ks_b)})
            models_and_eval.append((model, X_te, y_te))
            oof_parts.append(pd.DataFrame({"B_M": df_te["B_M"].values, "target": y_te, "bdt_score": p_te}))

        df_oof = pd.concat(oof_parts, ignore_index=True)
        r_bm = plot_mass_sculpting(df_oof, track, EXP_PLOTS_DIR / f"sculpting_{track}.png")
        fom = plot_fom_scan(df_oof, track, EXP_PLOTS_DIR / f"fom_{track}.png")
        m = evaluate_oof_metrics(df_oof)
        m.update({"n_features": len(feat_cols), "r_bm_bdt": r_bm, "fom": fom, "folds": fold_stats})
        results[track] = m

        # Ranking cech dla finalnego polaczonego modelu (na pierwszych 2 foldach dla szybkosci)
        rank_df = compute_feature_rankings(models_and_eval[:2], df_all, feat_cols, n_repeats=3)
        print_feature_rankings(rank_df, f"{track} COMBINED (exp7)", top_n=18)
        rank_df.to_csv(TABLES_DIR / f"rankings_{EXP_NAME}_{track}.csv", index=False)
        plot_feature_rankings(
            rank_df,
            EXP_PLOTS_DIR / f"feature_ranking_{track}.png",
            f"Feature Ranking — Combined BDT ({track})",
        )

    with open(TABLES_DIR / f"ablation_{EXP_NAME}.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n=== {EXP_NAME} ===")
    for trk, m in results.items():
        trees = [x["trees"] for x in m["folds"]]
        ks_min = min(x["ks_sig"] for x in m["folds"])
        print(f"  [{trk}] n_feat={m['n_features']} | trees={trees} | AUC={m['oof_auc']:.4f} | @98%={m['eff_at_98_rej']:.2f}% | @99%={m['eff_at_99_rej']:.2f}% | @99.5%={m['eff_at_995_rej']:.2f}% | r(B_M)={m['r_bm_bdt']:.4f} | min_KS_sig={ks_min:.3f}")


if __name__ == "__main__":
    run()
