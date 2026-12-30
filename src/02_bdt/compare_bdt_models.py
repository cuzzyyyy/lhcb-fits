"""Porownanie wszystkich wariantow BDT (Baseline, BDT+PID, 2-stage bez PID, 2-stage z PID).

Dodatkowo liczy ranking cech (Wasserstein, Gain, F-score, Permutation AUC) dla modelu baseline
(ktory zostal nienaruszony w train_bdt.py) i generuje wspolne wykresy ROC (pelny + zoom >= 90% rej).
"""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score, roc_curve
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import (
    BDT_PLOTS_DIR,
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
    plot_feature_rankings,
    print_feature_rankings,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_bdt_pid import load_with_pid
from train_bdt_twostage import (
    STAGE1_PID_FEATURES,
    STAGE1_TOPO_FEATURES,
    STAGE2_PID_FEATURES,
    STAGE2_TOPO_FEATURES,
    load_twostage_df,
)

TABLES_DIR = OUTPUT_DIR / "tables"


def eval_baseline_oof(track):
    """Ocenia zapisany model baseline (OOF) oraz liczy jego 4-metryczny ranking cech."""
    cfg = TRACK_CONFIGS[track]
    df_even = pd.concat(
        [
            load_and_engineer(cfg["even"]["sig"], label=1),
            load_and_engineer(cfg["even"]["bkg"], label=0, bkg_bm_min=BKG_BM_MIN),
        ],
        ignore_index=True,
    )
    df_odd = pd.concat(
        [
            load_and_engineer(cfg["odd"]["sig"], label=1),
            load_and_engineer(cfg["odd"]["bkg"], label=0, bkg_bm_min=BKG_BM_MIN),
        ],
        ignore_index=True,
    )
    feat_cols = get_feature_cols(df_even)
    df_full = pd.concat([df_even, df_odd], ignore_index=True)

    models_and_eval = []
    oof_parts = []
    for fold_name, df_te in [(f"{track}_even_model", df_odd), (f"{track}_odd_model", df_even)]:
        m = XGBClassifier()
        m.load_model(str(MODELS_DIR / f"{fold_name}.json"))
        X_te, y_te = df_te[feat_cols], df_te["target"].values
        p_te = m.predict_proba(X_te)[:, 1]
        models_and_eval.append((m, X_te, y_te))
        oof_parts.append(pd.DataFrame({"B_M": df_te["B_M"], "target": y_te, "bdt_score": p_te}))

    df_oof = pd.concat(oof_parts, ignore_index=True)
    rank_df = compute_feature_rankings(models_and_eval, df_full, feat_cols)
    print_feature_rankings(rank_df, f"{track} Baseline (no PID)", top_n=15)
    rank_df.to_csv(TABLES_DIR / f"rankings_bdt_baseline_{track}.csv", index=False)
    plot_feature_rankings(
        rank_df,
        BDT_PLOTS_DIR / f"feature_ranking_{track}.png",
        f"Feature Ranking — Baseline BDT ({track})",
    )
    return df_oof


def eval_pid_oof(track):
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
    feat_cols = get_feature_cols(df_even)
    oof_parts = []
    for fold_name, df_te in [(f"{track}_even_model", df_odd), (f"{track}_odd_model", df_even)]:
        m = XGBClassifier()
        m.load_model(str(MODELS_DIR / "pid" / f"{fold_name}.json"))
        p_te = m.predict_proba(df_te[feat_cols])[:, 1]
        oof_parts.append(
            pd.DataFrame({"B_M": df_te["B_M"], "target": df_te["target"].values, "bdt_score": p_te})
        )
    return pd.concat(oof_parts, ignore_index=True)


def eval_twostage_oof(track, use_pid: bool):
    mode_tag = "pid" if use_pid else "no_pid"
    s1_cols = STAGE1_TOPO_FEATURES + (STAGE1_PID_FEATURES if use_pid else [])
    s2_cols = STAGE2_TOPO_FEATURES + (STAGE2_PID_FEATURES if use_pid else [])
    cfg = TRACK_CONFIGS[track]
    df_even = pd.concat(
        [
            load_twostage_df(cfg["even"]["sig"], label=1),
            load_twostage_df(cfg["even"]["bkg"], label=0, bkg_bm_min=BKG_BM_MIN),
        ],
        ignore_index=True,
    )
    df_odd = pd.concat(
        [
            load_twostage_df(cfg["odd"]["sig"], label=1),
            load_twostage_df(cfg["odd"]["bkg"], label=0, bkg_bm_min=BKG_BM_MIN),
        ],
        ignore_index=True,
    )
    oof_parts = []
    for fold_name, df_te_raw in [(f"{track}_even_model", df_odd), (f"{track}_odd_model", df_even)]:
        df_te = df_te_raw.copy()
        m1 = XGBClassifier()
        m1.load_model(str(MODELS_DIR / f"twostage_{mode_tag}" / f"BDT1_{fold_name}.json"))
        df_te["BDT1_logit"] = m1.predict(df_te[s1_cols], output_margin=True)

        m2 = XGBClassifier()
        m2.load_model(str(MODELS_DIR / f"twostage_{mode_tag}" / f"BDT2_{fold_name}.json"))
        p_te = m2.predict_proba(df_te[s2_cols])[:, 1]
        oof_parts.append(
            pd.DataFrame({"B_M": df_te["B_M"], "target": df_te["target"].values, "bdt_score": p_te})
        )
    return pd.concat(oof_parts, ignore_index=True)


def plot_roc_comparison(track, variants_oof, out_path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    styles = {
        "Baseline (no PID)": ("gray", "--"),
        "1-stage + PID": ("tab:blue", "-"),
        "2-stage (no PID)": ("tab:orange", "-."),
        "2-stage + PID": ("tab:green", "-"),
    }

    for label, df_oof in variants_oof.items():
        y, p = df_oof["target"].values, df_oof["bdt_score"].values
        fpr, tpr, _ = roc_curve(y, p)
        auc = roc_auc_score(y, p)
        color, ls = styles[label]
        axes[0].plot(tpr, 1.0 - fpr, linestyle=ls, color=color, linewidth=2, label=f"{label} (AUC={auc:.4f})")
        axes[1].plot(tpr, 1.0 - fpr, linestyle=ls, color=color, linewidth=2, label=f"{label} (AUC={auc:.4f})")

    axes[0].set_xlabel("Signal efficiency (TPR)")
    axes[0].set_ylabel("Background rejection (1 - FPR)")
    axes[0].set_title(f"ROC comparison (full): {track}")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=9, loc="lower left")

    axes[1].set_xlim(0.70, 1.005)
    axes[1].set_ylim(0.94, 1.002)
    axes[1].axhline(0.99, color="black", linestyle=":", alpha=0.5, label="99% bkg rej")
    axes[1].set_xlabel("Signal efficiency (TPR)")
    axes[1].set_ylabel("Background rejection (1 - FPR)")
    axes[1].set_title(f"ROC comparison (high-rejection zoom): {track}")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=9, loc="lower left")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    rows = []

    for trk in ["DD", "LL"]:
        variants = {
            "Baseline (no PID)": eval_baseline_oof(trk),
            "1-stage + PID": eval_pid_oof(trk),
            "2-stage (no PID)": eval_twostage_oof(trk, use_pid=False),
            "2-stage + PID": eval_twostage_oof(trk, use_pid=True),
        }
        plot_roc_comparison(trk, variants, PLOTS_DIR / f"bdt_comparison_{trk}.png")

        for name, df_oof in variants.items():
            m = evaluate_oof_metrics(df_oof)
            bkg = df_oof[(df_oof["target"] == 0) & (df_oof["B_M"] >= BKG_BM_MIN)]
            r_bm = float(bkg["B_M"].corr(bkg["bdt_score"]))
            rows.append(
                {
                    "track": trk,
                    "variant": name,
                    "oof_auc": m["oof_auc"],
                    "eff@95%rej": m["eff_at_95_rej"],
                    "eff@98%rej": m["eff_at_98_rej"],
                    "eff@99%rej": m["eff_at_99_rej"],
                    "eff@99.5%rej": m["eff_at_995_rej"],
                    "r(B_M,BDT)": r_bm,
                }
            )

    comp_df = pd.DataFrame(rows)
    comp_df.to_csv(TABLES_DIR / "bdt_comparison.csv", index=False)

    print("\n" + "=" * 104)
    print(
        f"{'TRACK':<5} | {'VARIANT':<18} | {'OOF AUC':>8} | {'@95%rej':>8} | {'@98%rej':>8} | {'@99%rej':>8} | {'@99.5%':>8} | {'r(B_M)':>7}"
    )
    print("-" * 104)
    for _, r in comp_df.iterrows():
        print(
            f"{r['track']:<5} | {r['variant']:<18} | {r['oof_auc']:>8.4f} | "
            f"{r['eff@95%rej']:>7.2f}% | {r['eff@98%rej']:>7.2f}% | "
            f"{r['eff@99%rej']:>7.2f}% | {r['eff@99.5%rej']:>7.2f}% | {r['r(B_M,BDT)']:>7.4f}"
        )
    print("=" * 104)
