"""Eksperyment 2: Dwuetapowy (2-stage / "two-folded") GBDT zbudowany na bazie train_bdt.py.

Architektura wg notatki:
  Etap 1 (BDT1 — klasyfikator rozpadu Ds -> K K pi):
    - Sygnal : MC Ds -> K K pi
    - Tlo    : sidebandy masy D_M (D_M < 1948 lub D_M > 1988 MeV w danych B_M >= 5480)
    - Cechy  : WYLACZNIE zmienne wierzcholka Ds i hadronow H1, H2, H3 (opcjonalnie + PID H1/H2/H3)

  Etap 2 (BDT2 — klasyfikator rozpadu Bs -> Ds K*):
    - Sygnal : MC Bs -> Ds K*
    - Tlo    : gorny sideband masy B_M >= 5480 MeV
    - Cechy  : BDT1_logit ("jako zmienna") + zmienne Bs, KS0, Pi_Bachelor (opcjonalnie + PID Pi_Bachelor)

Zero data leakage miedzy foldami even/odd:
  - Dla zewnetrznego foldu `even` (testowanego na `odd`), BDT1_even jest trenowany wylacznie na `even`
    z wewnetrznym 3-fold OOF do wyznaczenia bezstronnego `BDT1_logit` na `even` dla treningu BDT2_even.
  - Zbior testowy `odd` nigdy nie jest dotykany ani przez BDT1_even, ani przez BDT2_even.
"""

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import uproot
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import (
    BDT_TRACK_CONFIGS as TRACK_CONFIGS,
    MODELS_DIR,
    OUTPUT_DIR,
    PLOTS_DIR,
)
from common.features import safe_log, transform_dira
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

TABLES_DIR = OUTPUT_DIR / "tables"

# Okno piku Ds (1968.3 +/- 20 MeV): wszystko na zewnatrz [1930, 1948) U (1988, 2010] to sidebandy D_M dla BDT1
DM_PEAK_MIN = 1948.0
DM_PEAK_MAX = 1988.0

# Surowe galezie potrzebne do obu etapow (bez prawdy MC)
STAGE_RAW_BRANCHES = [
    "B_M",
    "D_M",
    # --- Etap 1: Ds + KKpi ---
    "D_PT",
    "D_ENDV_CHI2NDOF",
    "D_MAXDOCACHI2",
    "D_OWNPV_FDCHI2",
    "D_OWNPV_IPCHI2",
    "D_OWNPV_DIRA",
    "MIN_H_PT",
    "MAX_H_PROBNN_GHOST",
    "H1_OWNPV_IPCHI2",
    "H2_OWNPV_IPCHI2",
    "H3_OWNPV_IPCHI2",
    "H1_TRACK_CHI2DOF",
    "H2_TRACK_CHI2DOF",
    "H3_TRACK_CHI2DOF",
    # --- Etap 2: Bs + KS0 + Pi_Bachelor + polaczenie Ds/KS0 z wierzcholkiem Bs ---
    "B_PT",
    "B_ENDV_CHI2NDOF",
    "B_OWNPV_IPCHI2",
    "B_OWNPV_FDCHI2",
    "B_OWNPV_DIRA",
    "B_MAXDOCACHI2",
    "B_DTF_PV_CHI2DOF",
    "B_D_FDCHI2_ORIVX",
    "B_D_DIRA_ORIVX",
    "KS0_PT",
    "KS0_ETA",
    "KS0_LOG_OWNPVVDRHO",
    "KS0_LOG_OWNPV_CHI2NDOF",
    "KS0_ENDV_CHI2NDOF",
    "B_KS0_FDCHI2_ORIVX",
    "B_KS0_DIRA_ORIVX",
    "MIN_Pi_KS0_PT",
    "Pi_Bachelor_PT",
    "Pi_Bachelor_OWNPV_IPCHI2",
    "Pi_Bachelor_PROBNN_GHOST",
    # --- PID (uzywane tylko gdy use_pid=True) ---
    "H1_PID_CUSTOM",
    "H2_PID_CUSTOM",
    "H3_PID_CUSTOM",
    "H1_PROBNN_P",
    "H2_PROBNN_P",
    "H3_PROBNN_P",
    "Pi_Bachelor_PID_CUSTOM",
    "Pi_Bachelor_PROBNN_P",
]

STAGE1_TOPO_FEATURES = [
    "D_PT",
    "log_D_ENDV_CHI2NDOF",
    "log_D_MAXDOCACHI2",
    "log_D_OWNPV_FDCHI2",
    "log_D_OWNPV_IPCHI2",
    "t_D_OWNPV_DIRA",
    "MIN_H_PT",
    "MAX_H_PROBNN_GHOST",
    "log_MIN_H_IPCHI2",
    "MAX_H_TRACK_CHI2DOF",
]

STAGE1_PID_FEATURES = [
    "H1_PID_CUSTOM",
    "H2_PID_CUSTOM",
    "H3_PID_CUSTOM",
    "H1_PROBNN_P",
    "H2_PROBNN_P",
    "H3_PROBNN_P",
]

STAGE2_TOPO_FEATURES = [
    "BDT1_logit",
    "B_PT",
    "log_B_ENDV_CHI2NDOF",
    "log_B_OWNPV_IPCHI2",
    "log_B_OWNPV_FDCHI2",
    "t_B_OWNPV_DIRA",
    "log_B_MAXDOCACHI2",
    "log_B_DTF_PV_CHI2DOF",
    "log_B_D_FDCHI2_ORIVX",
    "t_B_D_DIRA_ORIVX",
    "KS0_PT",
    "KS0_ETA",
    "KS0_LOG_OWNPVVDRHO",
    "KS0_LOG_OWNPV_CHI2NDOF",
    "log_KS0_ENDV_CHI2NDOF",
    "log_B_KS0_FDCHI2_ORIVX",
    "t_B_KS0_DIRA_ORIVX",
    "MIN_Pi_KS0_PT",
    "Pi_Bachelor_PT",
    "log_Pi_Bachelor_IPCHI2",
    "Pi_Bachelor_PROBNN_GHOST",
]

STAGE2_PID_FEATURES = [
    "Pi_Bachelor_PID_CUSTOM",
    "Pi_Bachelor_PROBNN_P",
]


def load_twostage_df(file_path, label, tree_name="DecayTree", bkg_bm_min=None):
    """Wczytuje i wylicza cechy dla obu etapow (Ds + Bs/KS0/Pi_Bachelor + PID)."""
    with uproot.open(str(Path(file_path))) as f:
        tree = f[tree_name]
        available = set(tree.keys())
        missing = [b for b in STAGE_RAW_BRANCHES if b not in available]
        if missing:
            raise KeyError(f"brak galezi w {file_path}: {missing}")
        raw = tree.arrays(STAGE_RAW_BRANCHES, library="pd")

    if label == 0 and bkg_bm_min is not None:
        raw = raw[raw["B_M"] >= bkg_bm_min].reset_index(drop=True)

    df = pd.DataFrame(index=raw.index)
    df["B_M"] = raw["B_M"]
    df["D_M"] = raw["D_M"]
    df["target"] = label
    # flaga czy zdarzenie tla lezy w czystych sidebandach masy D_M (do treningu BDT1)
    df["is_dm_sideband"] = (raw["D_M"] < DM_PEAK_MIN) | (raw["D_M"] > DM_PEAK_MAX)

    # --- Etap 1: cechy Ds i KKpi ---
    df["D_PT"] = raw["D_PT"]
    df["log_D_ENDV_CHI2NDOF"] = safe_log(raw["D_ENDV_CHI2NDOF"])
    df["log_D_MAXDOCACHI2"] = safe_log(raw["D_MAXDOCACHI2"])
    df["log_D_OWNPV_FDCHI2"] = safe_log(raw["D_OWNPV_FDCHI2"])
    df["log_D_OWNPV_IPCHI2"] = safe_log(raw["D_OWNPV_IPCHI2"])
    df["t_D_OWNPV_DIRA"] = transform_dira(raw["D_OWNPV_DIRA"])
    df["MIN_H_PT"] = raw["MIN_H_PT"]
    df["MAX_H_PROBNN_GHOST"] = raw["MAX_H_PROBNN_GHOST"]
    df["log_MIN_H_IPCHI2"] = safe_log(
        np.minimum.reduce(
            [raw["H1_OWNPV_IPCHI2"], raw["H2_OWNPV_IPCHI2"], raw["H3_OWNPV_IPCHI2"]]
        )
    )
    df["MAX_H_TRACK_CHI2DOF"] = np.maximum.reduce(
        [raw["H1_TRACK_CHI2DOF"], raw["H2_TRACK_CHI2DOF"], raw["H3_TRACK_CHI2DOF"]]
    )

    # --- Etap 2: cechy Bs, KS0, Pi_Bachelor ---
    df["B_PT"] = raw["B_PT"]
    df["log_B_ENDV_CHI2NDOF"] = safe_log(raw["B_ENDV_CHI2NDOF"])
    df["log_B_OWNPV_IPCHI2"] = safe_log(raw["B_OWNPV_IPCHI2"])
    df["log_B_OWNPV_FDCHI2"] = safe_log(raw["B_OWNPV_FDCHI2"])
    df["t_B_OWNPV_DIRA"] = transform_dira(raw["B_OWNPV_DIRA"])
    df["log_B_MAXDOCACHI2"] = safe_log(raw["B_MAXDOCACHI2"])
    df["log_B_DTF_PV_CHI2DOF"] = safe_log(raw["B_DTF_PV_CHI2DOF"])
    df["log_B_D_FDCHI2_ORIVX"] = safe_log(raw["B_D_FDCHI2_ORIVX"])
    df["t_B_D_DIRA_ORIVX"] = transform_dira(raw["B_D_DIRA_ORIVX"])
    df["KS0_PT"] = raw["KS0_PT"]
    df["KS0_ETA"] = raw["KS0_ETA"]
    df["KS0_LOG_OWNPVVDRHO"] = raw["KS0_LOG_OWNPVVDRHO"]
    df["KS0_LOG_OWNPV_CHI2NDOF"] = raw["KS0_LOG_OWNPV_CHI2NDOF"]
    df["log_KS0_ENDV_CHI2NDOF"] = safe_log(raw["KS0_ENDV_CHI2NDOF"])
    df["log_B_KS0_FDCHI2_ORIVX"] = safe_log(raw["B_KS0_FDCHI2_ORIVX"])
    df["t_B_KS0_DIRA_ORIVX"] = transform_dira(raw["B_KS0_DIRA_ORIVX"])
    df["MIN_Pi_KS0_PT"] = raw["MIN_Pi_KS0_PT"]
    df["Pi_Bachelor_PT"] = raw["Pi_Bachelor_PT"]
    df["log_Pi_Bachelor_IPCHI2"] = safe_log(raw["Pi_Bachelor_OWNPV_IPCHI2"])
    df["Pi_Bachelor_PROBNN_GHOST"] = raw["Pi_Bachelor_PROBNN_GHOST"]

    # --- PID ---
    for col in STAGE1_PID_FEATURES + STAGE2_PID_FEATURES:
        df[col] = raw[col].astype(np.float64)

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    return df


def make_xgb(spw, n_estimators=400, max_depth=3, early_stopping_rounds=30):
    kwargs = dict(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=20,
        reg_lambda=5.0,
        scale_pos_weight=spw,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )
    if early_stopping_rounds is not None:
        kwargs["early_stopping_rounds"] = early_stopping_rounds
    return XGBClassifier(**kwargs)


def fit_stage1_nested_oof(df_tr, df_te, s1_cols, n_inner_folds=3):
    """Trenuje BDT1 WYLACZNIE na df_tr (sig + bkg z sidebandow D_M) bez wycieku do df_te:
    - zwraca bezstronny wektor BDT1_logit dla calego df_tr (wewnetrzny 3-fold OOF),
    - zwraca BDT1_logit i BDT1_score dla calego df_te z modelu BDT1 dopasowanego na df_tr,
    - zwraca wytrenowany obiekt modelu BDT1 do zapisu i diagnostyki.
    """
    mask_s1_tr = (df_tr["target"] == 1) | ((df_tr["target"] == 0) & df_tr["is_dm_sideband"])
    s1_idx = np.where(mask_s1_tr.values)[0]
    other_idx = np.where(~mask_s1_tr.values)[0]  # zdarzenia tla w oknie piku D_M (nie braly udzialu w treningu BDT1)

    X_s1 = df_tr.iloc[s1_idx][s1_cols]
    y_s1 = df_tr.iloc[s1_idx]["target"].values

    skf = StratifiedKFold(n_splits=n_inner_folds, shuffle=True, random_state=42)
    tr_logit = np.zeros(len(df_tr), dtype=np.float64)
    other_preds = np.zeros(len(other_idx), dtype=np.float64)
    best_iters = []

    for in_tr, in_va in skf.split(X_s1, y_s1):
        X_it, y_it = X_s1.iloc[in_tr], y_s1[in_tr]
        X_iv, y_iv = X_s1.iloc[in_va], y_s1[in_va]
        spw = (y_it == 0).sum() / (y_it == 1).sum()
        m_in = make_xgb(spw, n_estimators=300, max_depth=3, early_stopping_rounds=25)
        m_in.fit(X_it, y_it, eval_set=[(X_iv, y_iv)], verbose=False)
        best_iters.append(m_in.best_iteration + 1)

        tr_logit[s1_idx[in_va]] = m_in.predict(X_iv, output_margin=True)
        if len(other_idx) > 0:
            other_preds += m_in.predict(df_tr.iloc[other_idx][s1_cols], output_margin=True) / n_inner_folds

    if len(other_idx) > 0:
        tr_logit[other_idx] = other_preds

    # Finalny model BDT1 na calym df_tr (liczba drzew = mediana z wewnetrznego CV, bez zagladania do df_te!)
    n_trees = max(30, int(np.median(best_iters)))
    spw_full = (y_s1 == 0).sum() / (y_s1 == 1).sum()
    bdt1_model = make_xgb(spw_full, n_estimators=n_trees, max_depth=3, early_stopping_rounds=None)
    bdt1_model.fit(X_s1, y_s1, verbose=False)

    te_logit = bdt1_model.predict(df_te[s1_cols], output_margin=True)
    te_prob = bdt1_model.predict_proba(df_te[s1_cols])[:, 1]
    return bdt1_model, tr_logit, te_logit, te_prob, n_trees


def train_twostage_for_track(track, use_pid: bool):
    mode_tag = "pid" if use_pid else "no_pid"
    plots_dir = PLOTS_DIR / f"bdt_twostage_{mode_tag}"
    models_dir = MODELS_DIR / f"twostage_{mode_tag}"
    plots_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    s1_cols = STAGE1_TOPO_FEATURES + (STAGE1_PID_FEATURES if use_pid else [])
    s2_cols = STAGE2_TOPO_FEATURES + (STAGE2_PID_FEATURES if use_pid else [])

    print(
        f"\n==================== [2-STAGE BDT ({mode_tag})] TRACK: {track} ===================="
    )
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

    ev_dmsb = ((df_even["target"] == 0) & df_even["is_dm_sideband"]).sum()
    od_dmsb = ((df_odd["target"] == 0) & df_odd["is_dm_sideband"]).sum()
    print(
        f"[{track}] Stage1 features={len(s1_cols)}, Stage2 features={len(s2_cols)} | "
        f"even: sig={(df_even['target']==1).sum()}, bkg={((df_even['target']==0)).sum()} (D_M sb={ev_dmsb}) | "
        f"odd: sig={(df_odd['target']==1).sum()}, bkg={((df_odd['target']==0)).sum()} (D_M sb={od_dmsb})"
    )

    folds = [
        (f"{track}_even_model", df_even, df_odd),
        (f"{track}_odd_model", df_odd, df_even),
    ]

    s1_summary = []
    s2_summary = []
    s1_models_and_eval = []
    s2_models_and_eval = []
    s2_oof_parts = []
    s1_oof_dm_parts = []
    df_full_with_bdt1_parts = []

    for run_tag, df_tr_raw, df_te_raw in folds:
        df_tr = df_tr_raw.copy()
        df_te = df_te_raw.copy()

        # --- ETAP 1: BDT1 (Ds -> KKpi) ---
        bdt1, tr_bdt1_logit, te_bdt1_logit, te_bdt1_prob, s1_trees = fit_stage1_nested_oof(
            df_tr, df_te, s1_cols
        )
        df_tr["BDT1_logit"] = tr_bdt1_logit
        df_te["BDT1_logit"] = te_bdt1_logit
        df_te["BDT1_score"] = te_bdt1_prob

        # Diagnostyka BDT1 (sig vs D_M sidebands na train i test)
        m1_tr = (df_tr["target"] == 1) | ((df_tr["target"] == 0) & df_tr["is_dm_sideband"])
        m1_te = (df_te["target"] == 1) | ((df_te["target"] == 0) & df_te["is_dm_sideband"])
        X1_tr, y1_tr = df_tr.loc[m1_tr, s1_cols], df_tr.loc[m1_tr, "target"].values
        X1_te, y1_te = df_te.loc[m1_te, s1_cols], df_te.loc[m1_te, "target"].values

        p1_tr = bdt1.predict_proba(X1_tr)[:, 1]
        m1_tr_mar = bdt1.predict(X1_tr, output_margin=True)
        p1_te = bdt1.predict_proba(X1_te)[:, 1]
        m1_te_mar = bdt1.predict(X1_te, output_margin=True)

        auc1_tr, auc1_te, ks1_s, ks1_b = plot_diagnostics(
            y1_tr,
            p1_tr,
            m1_tr_mar,
            y1_te,
            p1_te,
            m1_te_mar,
            s1_cols,
            bdt1.feature_importances_,
            f"BDT1_{run_tag}",
            plots_dir / f"diag_BDT1_{run_tag}.png",
        )
        bdt1.save_model(str(models_dir / f"BDT1_{run_tag}.json"))
        s1_summary.append((f"BDT1_{run_tag}", s1_trees, auc1_tr, auc1_te, ks1_s, ks1_b))
        s1_models_and_eval.append((bdt1, X1_te, y1_te))
        s1_oof_dm_parts.append(
            pd.DataFrame({"target": y1_te, "bdt_score": p1_te})
        )

        # --- ETAP 2: BDT2 (Bs -> Ds K* z BDT1_logit jako zmienna wejsciowa) ---
        X2_tr, y2_tr = df_tr[s2_cols], df_tr["target"].values
        X2_te, y2_te = df_te[s2_cols], df_te["target"].values

        spw2 = (y2_tr == 0).sum() / (y2_tr == 1).sum()
        bdt2 = make_xgb(spw2, n_estimators=400, max_depth=3, early_stopping_rounds=30)
        bdt2.fit(X2_tr, y2_tr, eval_set=[(X2_te, y2_te)], verbose=False)

        p2_tr = bdt2.predict_proba(X2_tr)[:, 1]
        p2_te = bdt2.predict_proba(X2_te)[:, 1]
        m2_tr_mar = bdt2.predict(X2_tr, output_margin=True)
        m2_te_mar = bdt2.predict(X2_te, output_margin=True)

        auc2_tr, auc2_te, ks2_s, ks2_b = plot_diagnostics(
            y2_tr,
            p2_tr,
            m2_tr_mar,
            y2_te,
            p2_te,
            m2_te_mar,
            s2_cols,
            bdt2.feature_importances_,
            f"BDT2_{run_tag}",
            plots_dir / f"diag_BDT2_{run_tag}.png",
        )
        bdt2.save_model(str(models_dir / f"BDT2_{run_tag}.json"))
        s2_summary.append((f"BDT2_{run_tag}", bdt2.best_iteration, auc2_tr, auc2_te, ks2_s, ks2_b))
        s2_models_and_eval.append((bdt2, X2_te, y2_te))

        oof_df = df_te[["B_M", "D_M", "target", "BDT1_score", "BDT1_logit"]].copy()
        oof_df["bdt_score"] = p2_te
        s2_oof_parts.append(oof_df)
        df_full_with_bdt1_parts.append(df_te)

    # Zbiorcza analiza OOF dla Etapu 1 i Etapu 2
    df_s1_oof = pd.concat(s1_oof_dm_parts, ignore_index=True)
    s1_oof_auc = float(roc_auc_score(df_s1_oof["target"], df_s1_oof["bdt_score"]))
    df_s2_oof = pd.concat(s2_oof_parts, ignore_index=True)
    df_full_s2 = pd.concat(df_full_with_bdt1_parts, ignore_index=True)

    # Sprawdzenie co daje luzne ciecie na samym BDT1 (strzalka z notatki)
    sig_s1 = df_s2_oof.loc[df_s2_oof["target"] == 1, "BDT1_score"].values
    bkg_s1 = df_s2_oof.loc[df_s2_oof["target"] == 0, "BDT1_score"].values
    print(f"\n--- Etap 1 (BDT1 Ds->KKpi) OOF AUC (vs D_M sidebands) = {s1_oof_auc:.4f} ---")
    for cut in (0.10, 0.20, 0.30, 0.50):
        print(
            f"  BDT1 >= {cut:.2f}: sig eff = {100*(sig_s1>=cut).mean():5.2f}% | "
            f"B_M-sideband bkg rej = {100*(bkg_s1<cut).mean():5.2f}%"
        )

    print_mass_correlations(df_full_s2, s2_cols, f"{track} BDT2 ({mode_tag})")

    r_bm_bdt = plot_mass_sculpting(df_s2_oof, track, plots_dir / f"sculpting_{track}.png")
    fom_summary = plot_fom_scan(df_s2_oof, track, plots_dir / f"fom_{track}.png")
    oof_metrics = evaluate_oof_metrics(df_s2_oof)
    oof_metrics["stage1_oof_auc"] = s1_oof_auc
    oof_metrics["r_bm_bdt"] = r_bm_bdt
    oof_metrics["fom"] = fom_summary

    # Rankingi cech (Wasserstein, Gain, F-score, Permutation AUC) dla BDT1 i BDT2
    df_full_s1 = df_full_s2[(df_full_s2["target"] == 1) | ((df_full_s2["target"] == 0) & df_full_s2["is_dm_sideband"])]
    rank_s1 = compute_feature_rankings(s1_models_and_eval, df_full_s1, s1_cols)
    print_feature_rankings(rank_s1, f"{track} Stage-1 BDT1 ({mode_tag})", top_n=16)
    rank_s1.to_csv(TABLES_DIR / f"rankings_twostage_{mode_tag}_BDT1_{track}.csv", index=False)
    plot_feature_rankings(
        rank_s1,
        plots_dir / f"feature_ranking_BDT1_{track}.png",
        f"Feature Ranking — Stage 1 BDT1 ({mode_tag}, {track})",
    )

    rank_s2 = compute_feature_rankings(s2_models_and_eval, df_full_s2, s2_cols)
    print_feature_rankings(rank_s2, f"{track} Stage-2 BDT2 ({mode_tag})", top_n=18)
    rank_s2.to_csv(TABLES_DIR / f"rankings_twostage_{mode_tag}_BDT2_{track}.csv", index=False)
    plot_feature_rankings(
        rank_s2,
        plots_dir / f"feature_ranking_BDT2_{track}.png",
        f"Feature Ranking — Stage 2 BDT2 ({mode_tag}, {track})",
    )

    return s1_summary, s2_summary, oof_metrics


def run_mode(use_pid: bool):
    mode_tag = "pid" if use_pid else "no_pid"
    all_s1, all_s2 = [], []
    metrics_by_track = {}
    for trk in ["DD", "LL"]:
        s1, s2, m = train_twostage_for_track(trk, use_pid=use_pid)
        all_s1.extend(s1)
        all_s2.extend(s2)
        metrics_by_track[trk] = m

    with open(TABLES_DIR / f"summary_twostage_{mode_tag}.json", "w") as fout:
        json.dump(metrics_by_track, fout, indent=2)

    print("\n" + "=" * 92)
    print(
        f"{'MODEL (2-STAGE ' + mode_tag + ')':<24} | {'TREES':>5} | {'AUC_TR':>8} | {'AUC_TE':>8} | {'KS_SIG':>8} | {'KS_BKG':>8}"
    )
    print("-" * 92)
    for tag, best_it, auc_tr, auc_te, ks_s, ks_b in all_s1 + all_s2:
        print(
            f"{tag:<24} | {best_it:>5} | {auc_tr:>8.4f} | {auc_te:>8.4f} | {ks_s:>8.3f} | {ks_b:>8.3f}"
        )
    print("=" * 92)
    print(f"\nZbiorcze metryki OOF (2-stage {mode_tag}):")
    for trk, m in metrics_by_track.items():
        print(
            f"  [{trk}] BDT1 AUC={m['stage1_oof_auc']:.4f} | BDT2 OOF AUC={m['oof_auc']:.4f} | "
            f"eps_sig @95%rej={m['eff_at_95_rej']:.2f}% | "
            f"@98%rej={m['eff_at_98_rej']:.2f}% | "
            f"@99%rej={m['eff_at_99_rej']:.2f}% | "
            f"@99.5%rej={m['eff_at_995_rej']:.2f}% | "
            f"r(B_M,BDT)={m['r_bm_bdt']:.4f}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Dwuetapowy (BDT1: Ds->KKpi, BDT2: Bs->DsK*) klasyfikator XGBoost."
    )
    parser.add_argument(
        "--mode",
        choices=["no_pid", "pid", "both"],
        default="both",
        help="Wariant cech: bez PID, z PID lub oba po kolei (domyslnie: both).",
    )
    args = parser.parse_args()

    if args.mode in ("no_pid", "both"):
        run_mode(use_pid=False)
    if args.mode in ("pid", "both"):
        run_mode(use_pid=True)
