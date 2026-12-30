"""Eksperyment 1: 2-fold GBDT z dodatkowymi zmiennymi PID (zbudowany na bazie train_bdt.py).

Uzywa zmiennych PROBNN / PID_CUSTOM (PROBNN_K*(1-PROBNN_PI) dla K i PROBNN_PI*(1-PROBNN_K) dla pi)
oraz PROBNN_P zamiast surowego DLL PID_K, poniewaz surowe PID_K na pionach w nieskalibrowanym MC
ma duze przesuniecie MC-vs-Data (~-45 vs ~-16 mimo identycznego PROBNN_PI ~ 0.99).
"""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import uproot
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import (
    BDT_TRACK_CONFIGS as TRACK_CONFIGS,
    MODELS_DIR,
    OUTPUT_DIR,
    PLOTS_DIR,
)
from common.features import get_feature_cols, load_and_engineer
from common.bdt_diagnostics import (
    BKG_BM_MIN,
    compute_feature_rankings,
    evaluate_oof_metrics,
    plot_diagnostics,
    plot_feature_rankings,
    plot_fom_scan,
    plot_mass_sculpting,
    print_feature_rankings,
    print_mass_correlations,
)

PID_PLOTS_DIR = PLOTS_DIR / "bdt_pid"
PID_MODELS_DIR = MODELS_DIR / "pid"
TABLES_DIR = OUTPUT_DIR / "tables"

# Zmienne PID dla 4 stabilnych hadronow z rozpadu Bs -> Ds(K K pi) K*(KS0 pi)
# H1, H2 = K+/- ; H3, Pi_Bachelor = pi+/-
PID_BRANCHES = [
    "H1_PID_CUSTOM",
    "H2_PID_CUSTOM",
    "H3_PID_CUSTOM",
    "Pi_Bachelor_PID_CUSTOM",
    "H1_PROBNN_P",
    "H2_PROBNN_P",
    "H3_PROBNN_P",
    "Pi_Bachelor_PROBNN_P",
]


def load_with_pid(file_path, label, tree_name="DecayTree", bkg_bm_min=None):
    """Wczytuje standardowe 25 cech topologiczno-kinematycznych i dolacza 8 cech PID."""
    df = load_and_engineer(
        file_path, label=label, tree_name=tree_name, bkg_bm_min=bkg_bm_min
    )

    with uproot.open(str(Path(file_path))) as f:
        tree = f[tree_name]
        available = set(tree.keys())
        missing = [b for b in PID_BRANCHES if b not in available]
        if missing:
            raise KeyError(f"brak galezi PID w {file_path}: {missing}")
        need = ["B_M"] + PID_BRANCHES if (label == 0 and bkg_bm_min is not None) else PID_BRANCHES
        pid_df = tree.arrays(need, library="pd")

    if label == 0 and bkg_bm_min is not None:
        pid_df = pid_df[pid_df["B_M"] >= bkg_bm_min].reset_index(drop=True)

    for col in PID_BRANCHES:
        df[col] = pid_df[col].astype(np.float64)

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    return df


def train_for_track(track):
    PID_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    PID_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    print(f"\n==================== [BDT + PID] TRACK: {track} ====================")
    cfg = TRACK_CONFIGS[track]

    df_even = pd.concat(
        [
            load_with_pid(cfg["even"]["sig"], label=1),
            load_with_pid(cfg["even"]["bkg"], label=0, bkg_bm_min=BKG_BM_MIN),
        ],
        ignore_index=True,
    )
    df_odd = pd.concat(
        [
            load_with_pid(cfg["odd"]["sig"], label=1),
            load_with_pid(cfg["odd"]["bkg"], label=0, bkg_bm_min=BKG_BM_MIN),
        ],
        ignore_index=True,
    )

    feature_cols = get_feature_cols(df_even)
    df_full = pd.concat([df_even, df_odd], ignore_index=True)

    print(
        f"[{track}] features={len(feature_cols)} | "
        f"even: sig={(df_even['target']==1).sum()}, bkg={(df_even['target']==0).sum()} | "
        f"odd: sig={(df_odd['target']==1).sum()}, bkg={(df_odd['target']==0).sum()}"
    )

    print_mass_correlations(df_full, feature_cols, f"{track} (BDT+PID)")

    folds = [
        (f"{track}_even_model", df_even, df_odd),
        (f"{track}_odd_model", df_odd, df_even),
    ]

    summary = []
    oof_parts = []
    models_and_eval = []

    for run_tag, df_tr, df_te in folds:
        X_tr, y_tr = df_tr[feature_cols], df_tr["target"].values
        X_te, y_te = df_te[feature_cols], df_te["target"].values

        spw = (y_tr == 0).sum() / (y_tr == 1).sum()

        model = XGBClassifier(
            n_estimators=400,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=20,
            reg_lambda=5.0,
            scale_pos_weight=spw,
            eval_metric="logloss",
            early_stopping_rounds=30,
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X_tr, y_tr, eval_set=[(X_te, y_te)], verbose=False)

        p_tr = model.predict_proba(X_tr)[:, 1]
        p_te = model.predict_proba(X_te)[:, 1]
        m_tr = model.predict(X_tr, output_margin=True)
        m_te = model.predict(X_te, output_margin=True)

        auc_tr, auc_te, ks_sig, ks_bkg = plot_diagnostics(
            y_tr,
            p_tr,
            m_tr,
            y_te,
            p_te,
            m_te,
            feature_cols,
            model.feature_importances_,
            run_tag,
            PID_PLOTS_DIR / f"diag_{run_tag}.png",
        )

        model.save_model(str(PID_MODELS_DIR / f"{run_tag}.json"))
        summary.append((run_tag, model.best_iteration, auc_tr, auc_te, ks_sig, ks_bkg))
        models_and_eval.append((model, X_te, y_te))

        oof_df = df_te[["B_M", "D_M", "target"]].copy()
        oof_df["bdt_score"] = p_te
        oof_parts.append(oof_df)

    df_oof = pd.concat(oof_parts, ignore_index=True)
    r_bm_bdt = plot_mass_sculpting(df_oof, track, PID_PLOTS_DIR / f"sculpting_{track}.png")
    fom_summary = plot_fom_scan(df_oof, track, PID_PLOTS_DIR / f"fom_{track}.png")
    oof_metrics = evaluate_oof_metrics(df_oof)
    oof_metrics["r_bm_bdt"] = r_bm_bdt
    oof_metrics["fom"] = fom_summary

    # Ranking cech wg notatki: Wasserstein, Gain, F-score, Permutation importance
    rank_df = compute_feature_rankings(models_and_eval, df_full, feature_cols)
    print_feature_rankings(rank_df, f"{track} BDT+PID", top_n=18)
    rank_df.to_csv(TABLES_DIR / f"rankings_bdt_pid_{track}.csv", index=False)
    plot_feature_rankings(
        rank_df,
        PID_PLOTS_DIR / f"feature_ranking_{track}.png",
        f"Feature Ranking — BDT + PID ({track})",
    )

    return summary, oof_metrics


if __name__ == "__main__":
    all_summary = []
    metrics_by_track = {}
    for trk in ["DD", "LL"]:
        s, m = train_for_track(trk)
        all_summary.extend(s)
        metrics_by_track[trk] = m

    with open(TABLES_DIR / "summary_bdt_pid.json", "w") as fout:
        json.dump(metrics_by_track, fout, indent=2)

    print("\n" + "=" * 86)
    print(
        f"{'MODEL (BDT+PID)':<18} | {'TREES':>5} | {'AUC_TR':>8} | {'AUC_TE':>8} | {'KS_SIG':>8} | {'KS_BKG':>8}"
    )
    print("-" * 86)
    for tag, best_it, auc_tr, auc_te, ks_s, ks_b in all_summary:
        print(
            f"{tag:<18} | {best_it:>5} | {auc_tr:>8.4f} | {auc_te:>8.4f} | {ks_s:>8.3f} | {ks_b:>8.3f}"
        )
    print("=" * 86)
    print("\nZbiorcze metryki OOF (BDT + PID):")
    for trk, m in metrics_by_track.items():
        print(
            f"  [{trk}] OOF AUC={m['oof_auc']:.4f} | "
            f"eps_sig @95%rej={m['eff_at_95_rej']:.2f}% | "
            f"@98%rej={m['eff_at_98_rej']:.2f}% | "
            f"@99%rej={m['eff_at_99_rej']:.2f}% | "
            f"@99.5%rej={m['eff_at_995_rej']:.2f}% | "
            f"r(B_M,BDT)={m['r_bm_bdt']:.4f}"
        )
