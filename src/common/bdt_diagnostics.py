"""Wspolna diagnostyka BDT, skan FOM, mass sculpting oraz ranking cech
(Wasserstein distance, Gain, F-score, Permutation importance)."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score, roc_curve

BKG_BM_MIN = 5480.0

EXPECTED_YIELDS = {
    "DD": {"n_sig": 500.0, "n_bkg": 15000.0},
    "LL": {"n_sig": 500.0, "n_bkg": 10000.0},
}


def print_mass_correlations(df, feature_cols, tag, bkg_bm_min=BKG_BM_MIN):
    """Wypisuje korelacje Pearsona cech z B_M (sig i bkg osobno) oraz D_M (sig)."""
    print(
        f"\n--- korelacje cech z B_M i D_M ({tag}, bkg B_M >= {bkg_bm_min:.0f} MeV) ---"
    )
    print(
        f"{'FEATURE':<28} | {'r(B_M) sig':>10} | {'r(B_M) bkg':>10} | {'r(D_M) sig':>10}"
    )
    print("-" * 68)
    sig = df[df["target"] == 1]
    bkg = df[df["target"] == 0]
    for col in feature_cols:
        r_b_sig = sig[col].corr(sig["B_M"])
        r_b_bkg = bkg[col].corr(bkg["B_M"])
        r_d_sig = sig[col].corr(sig["D_M"])
        flag = (
            "  <-- UWAGA"
            if max(abs(r_b_sig), abs(r_b_bkg), abs(r_d_sig)) > 0.05
            else ""
        )
        print(
            f"{col:<28} | {r_b_sig:>10.3f} | {r_b_bkg:>10.3f} | {r_d_sig:>10.3f}{flag}"
        )


def compute_feature_rankings(models_and_eval, df_full, feature_cols, n_repeats=5):
    """Liczy 4 rankingi waznosci cech dla zbioru foldow:
    1. wasserstein : standaryzowana (z-score) odleglosc Wassersteina miedzy sig i bkg
    2. gain        : sredni XGBoost gain na podzialach (srednia po foldach)
    3. fscore      : XGBoost weight / F-score = liczba podzialow uzywajacych cechy (srednia po foldach)
    4. perm_auc    : spadek ROC AUC po losowej permutacji cechy na zbiorze testowym OOF (srednia po foldach)
    """
    sig = df_full[df_full["target"] == 1]
    bkg = df_full[df_full["target"] == 0]

    # 1. Standaryzowana odleglosc Wassersteina (z-score na wspolnym sig+bkg zeby porownywac rozne jednostki)
    w_dist = {}
    for col in feature_cols:
        sv = sig[col].dropna().to_numpy(dtype=np.float64)
        bv = bkg[col].dropna().to_numpy(dtype=np.float64)
        allv = np.concatenate([sv, bv])
        std = np.std(allv)
        if std > 0 and len(sv) > 0 and len(bv) > 0:
            mu = np.mean(allv)
            w_dist[col] = float(wasserstein_distance((sv - mu) / std, (bv - mu) / std))
        else:
            w_dist[col] = 0.0

    # 2 & 3. XGBoost gain i F-score (weight) z boostera kazdego foldu
    gain_acc = {c: 0.0 for c in feature_cols}
    fscore_acc = {c: 0.0 for c in feature_cols}
    perm_acc = {c: 0.0 for c in feature_cols}
    perm_std_acc = {c: 0.0 for c in feature_cols}
    n_folds = len(models_and_eval)

    for model, X_te, y_te in models_and_eval:
        booster = model.get_booster()
        g_map = booster.get_score(importance_type="gain")
        w_map = booster.get_score(importance_type="weight")
        for c in feature_cols:
            gain_acc[c] += float(g_map.get(c, 0.0)) / n_folds
            fscore_acc[c] += float(w_map.get(c, 0.0)) / n_folds

        # 4. Permutation importance na zbiorze testowym OOF (bez wycieku z treningu)
        perm = permutation_importance(
            model,
            X_te,
            y_te,
            scoring="roc_auc",
            n_repeats=n_repeats,
            random_state=42,
            n_jobs=-1,
        )
        for i, c in enumerate(feature_cols):
            perm_acc[c] += float(perm.importances_mean[i]) / n_folds
            perm_std_acc[c] += float(perm.importances_std[i]) / n_folds

    rank_df = pd.DataFrame(
        {
            "feature": feature_cols,
            "wasserstein": [w_dist[c] for c in feature_cols],
            "gain": [gain_acc[c] for c in feature_cols],
            "fscore": [fscore_acc[c] for c in feature_cols],
            "perm_auc": [perm_acc[c] for c in feature_cols],
            "perm_std": [perm_std_acc[c] for c in feature_cols],
        }
    )
    rank_df = rank_df.sort_values("perm_auc", ascending=False).reset_index(drop=True)
    return rank_df


def print_feature_rankings(rank_df, tag, top_n=15):
    print(f"\n--- Ranking cech ({tag} | sortowanie po Permutation AUC) ---")
    print(
        f"{'FEATURE':<28} | {'WASSERSTEIN':>11} | {'GAIN':>10} | {'F-SCORE':>8} | {'PERM_AUC':>10}"
    )
    print("-" * 79)
    for _, row in rank_df.head(top_n).iterrows():
        print(
            f"{row['feature']:<28} | {row['wasserstein']:>11.4f} | "
            f"{row['gain']:>10.2f} | {row['fscore']:>8.1f} | {row['perm_auc']:>10.5f}"
        )


def plot_feature_rankings(rank_df, out_path: Path, title: str, top_n=15):
    """Plansza 2x2: Top-N cech wedlug Wasserstein, Gain, F-score i Permutation AUC."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    specs = [
        ("wasserstein", "Wasserstein distance (z-scored)", "teal", axes[0, 0]),
        ("gain", "XGBoost Gain (avg across folds)", "steelblue", axes[0, 1]),
        ("fscore", "XGBoost F-score / split count", "darkorange", axes[1, 0]),
        ("perm_auc", "Permutation importance (dROC AUC, OOF)", "crimson", axes[1, 1]),
    ]

    for col, xlabel, color, ax in specs:
        sub = rank_df.sort_values(col, ascending=False).head(top_n).iloc[::-1]
        if col == "perm_auc":
            ax.barh(sub["feature"], sub[col], xerr=sub["perm_std"], color=color, alpha=0.85)
        else:
            ax.barh(sub["feature"], sub[col], color=color, alpha=0.85)
        ax.set_xlabel(xlabel)
        ax.set_title(f"Top {min(top_n, len(sub))}: {col}")
        ax.grid(axis="x", alpha=0.25)

    fig.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_diagnostics(
    y_train,
    p_train,
    m_train,
    y_test,
    p_test,
    m_test,
    feature_cols,
    importances,
    run_tag,
    out_path: Path,
):
    """Plansza 2x2: overtraining (log Y), overtraining (logit), ROC i Top-12 gain."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(15, 11))

    bins_p = np.linspace(0, 1, 41)
    centers_p = 0.5 * (bins_p[:-1] + bins_p[1:])
    sig_tr, bkg_tr = p_train[y_train == 1], p_train[y_train == 0]
    sig_te, bkg_te = p_test[y_test == 1], p_test[y_test == 0]

    ks_sig = ks_2samp(sig_tr, sig_te).pvalue
    ks_bkg = ks_2samp(bkg_tr, bkg_te).pvalue

    ax = axes[0, 0]
    ax.hist(sig_tr, bins=bins_p, density=True, alpha=0.35, color="tab:blue", label="Sig (train)")
    ax.hist(bkg_tr, bins=bins_p, density=True, alpha=0.35, color="tab:red", label="Bkg (train)")
    h_sig_te, _ = np.histogram(sig_te, bins=bins_p, density=True)
    h_bkg_te, _ = np.histogram(bkg_te, bins=bins_p, density=True)
    ax.plot(centers_p, h_sig_te, "o", markersize=3.5, color="navy", label=f"Sig (test) KS p={ks_sig:.2f}")
    ax.plot(centers_p, h_bkg_te, "o", markersize=3.5, color="darkred", label=f"Bkg (test) KS p={ks_bkg:.2f}")
    ax.set_yscale("log")
    ax.set_ylim(1e-2, 1e2)
    ax.set_xlabel("BDT response (probability)")
    ax.set_ylabel("Density (log scale)")
    ax.set_title(f"Overtraining (log Y): {run_tag}")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    msig_tr, mbkg_tr = m_train[y_train == 1], m_train[y_train == 0]
    msig_te, mbkg_te = m_test[y_test == 1], m_test[y_test == 0]
    lo = np.percentile(np.concatenate([m_train, m_test]), 0.5)
    hi = np.percentile(np.concatenate([m_train, m_test]), 99.5)
    bins_m = np.linspace(lo, hi, 45)
    centers_m = 0.5 * (bins_m[:-1] + bins_m[1:])

    ax = axes[0, 1]
    ax.hist(msig_tr, bins=bins_m, density=True, alpha=0.35, color="tab:blue", label="Sig (train)")
    ax.hist(mbkg_tr, bins=bins_m, density=True, alpha=0.35, color="tab:red", label="Bkg (train)")
    hm_sig_te, _ = np.histogram(msig_te, bins=bins_m, density=True)
    hm_bkg_te, _ = np.histogram(mbkg_te, bins=bins_m, density=True)
    ax.plot(centers_m, hm_sig_te, "o", markersize=3.5, color="navy", label="Sig (test)")
    ax.plot(centers_m, hm_bkg_te, "o", markersize=3.5, color="darkred", label="Bkg (test)")
    ax.set_xlabel("BDT raw margin (logit)")
    ax.set_ylabel("Density")
    ax.set_title(f"Overtraining (logit): {run_tag}")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    fpr_tr, tpr_tr, _ = roc_curve(y_train, p_train)
    fpr_te, tpr_te, _ = roc_curve(y_test, p_test)
    auc_tr = roc_auc_score(y_train, p_train)
    auc_te = roc_auc_score(y_test, p_test)
    ax.plot(tpr_tr, 1.0 - fpr_tr, "--", label=f"Train AUC = {auc_tr:.4f}")
    ax.plot(tpr_te, 1.0 - fpr_te, "-", linewidth=2, label=f"Test AUC = {auc_te:.4f}")
    ax.set_xlabel("Signal efficiency (TPR)")
    ax.set_ylabel("Background rejection (1 - FPR)")
    ax.set_title(f"ROC curve: {run_tag}")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)

    ax = axes[1, 1]
    order = np.argsort(importances)[-12:]
    ax.barh([feature_cols[i] for i in order], importances[order], color="steelblue")
    ax.set_xlabel("Feature importance (gain)")
    ax.set_title(f"Top 12 features: {run_tag}")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)

    return auc_tr, auc_te, ks_sig, ks_bkg


def plot_mass_sculpting(df_oof, track, out_path: Path, bkg_bm_min=BKG_BM_MIN):
    """Sprawdza, czy ciecia na BDT (OOF) deformuja ksztalt B_M w czystym sidebandzie."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    bkg = df_oof[(df_oof["target"] == 0) & (df_oof["B_M"] >= bkg_bm_min)]
    m_all = bkg["B_M"].values
    s_all = bkg["bdt_score"].values
    r_bm_bdt = float(bkg["B_M"].corr(bkg["bdt_score"]))

    cuts = [0.0, 0.5, 0.8, 0.9, 0.95]
    bins = np.linspace(bkg_bm_min, m_all.max(), 18)
    centers = 0.5 * (bins[:-1] + bins[1:])

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(9, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1.2]}
    )
    h_ref, _ = np.histogram(m_all, bins=bins, density=True)

    print(
        f"\n--- Mass sculpting check B_M >= {bkg_bm_min:.0f} MeV "
        f"({track}, OOF | r(B_M, BDT) = {r_bm_bdt:.4f}) ---"
    )
    for cut in cuts:
        mask = s_all >= cut
        m_cut = m_all[mask]
        n_surv = len(m_cut)
        if n_surv < 40:
            print(f"  BDT >= {cut:.2f}: za malo zdarzen tla ({n_surv}), pomijam na wykresie")
            continue

        ks_p = 1.0 if cut == 0.0 else ks_2samp(m_all, m_cut).pvalue
        print(
            f"  BDT >= {cut:.2f}: N_bkg = {n_surv:>6} ({100.0*n_surv/len(m_all):5.2f}%) | "
            f"KS p vs no-cut = {ks_p:.3f}"
        )

        h_cut, _ = np.histogram(m_cut, bins=bins, density=True)
        counts_raw, _ = np.histogram(m_cut, bins=bins)
        bin_w = bins[1] - bins[0]
        err_dens = np.sqrt(np.maximum(counts_raw, 1)) / (n_surv * bin_w)

        lbl = (
            f"No cut (N={n_surv})"
            if cut == 0.0
            else f"BDT >= {cut:.2f} (N={n_surv}, KS p={ks_p:.2f})"
        )
        lw = 2.2 if cut == 0.0 else 1.5
        ax_top.step(centers, h_cut, where="mid", linewidth=lw, label=lbl)

        if cut > 0.0:
            ratio = np.divide(h_cut, h_ref, out=np.full_like(h_cut, np.nan), where=h_ref > 0)
            ratio_err = np.divide(err_dens, h_ref, out=np.zeros_like(err_dens), where=h_ref > 0)
            ax_bot.errorbar(
                centers, ratio, yerr=ratio_err, fmt="o-", markersize=3, linewidth=1, label=f">={cut:.2f}"
            )

    ax_top.set_ylabel("Normalized density")
    ax_top.set_title(
        f"Mass sculpting check (B_M >= {bkg_bm_min:.0f} MeV, OOF): {track} | r(B_M, BDT)={r_bm_bdt:.3f}"
    )
    ax_top.grid(alpha=0.25)
    ax_top.legend(fontsize=8)

    ax_bot.axhline(1.0, color="black", linestyle="--", linewidth=1)
    ax_bot.set_ylim(0.4, 1.6)
    ax_bot.set_xlabel("B_M [MeV]")
    ax_bot.set_ylabel("Cut / No cut")
    ax_bot.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return r_bm_bdt


def plot_fom_scan(df_oof, track, out_path: Path, expected_yields=None):
    """Skanuje prog ciecia BDT (OOF) dla Punzi FOM (a=3, a=5) oraz S/sqrt(S+B)."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if expected_yields is None:
        expected_yields = EXPECTED_YIELDS

    sig_scores = df_oof.loc[df_oof["target"] == 1, "bdt_score"].values
    bkg_scores = df_oof.loc[df_oof["target"] == 0, "bdt_score"].values

    n_sig_exp = expected_yields[track]["n_sig"]
    n_bkg_exp = expected_yields[track]["n_bkg"]

    thresholds = np.unique(
        np.concatenate([np.linspace(0.0, 0.90, 91), np.linspace(0.90, 0.999, 250)])
    )
    eps_s = np.array([(sig_scores >= t).mean() for t in thresholds])
    eps_b = np.array([(bkg_scores >= t).mean() for t in thresholds])

    S = n_sig_exp * eps_s
    B = n_bkg_exp * eps_b

    sig_classic = np.divide(S, np.sqrt(S + B), out=np.zeros_like(S), where=(S + B) > 0)
    punzi_3 = eps_s / (3.0 / 2.0 + np.sqrt(B))
    punzi_5 = eps_s / (5.0 / 2.0 + np.sqrt(B))

    idx_cl = int(np.argmax(sig_classic))
    idx_p3 = int(np.argmax(punzi_3))
    idx_p5 = int(np.argmax(punzi_5))

    print(
        f"\n--- FOM scan ({track}, OOF | robocze N_sig={n_sig_exp:.0f}, N_bkg={n_bkg_exp:.0f}) ---"
    )
    fom_summary = {}
    for name, idx in [
        ("S/sqrt(S+B)", idx_cl),
        ("Punzi (a=3)", idx_p3),
        ("Punzi (a=5)", idx_p5),
    ]:
        t_opt = float(thresholds[idx])
        es = float(100.0 * eps_s[idx])
        br = float(100.0 * (1.0 - eps_b[idx]))
        fom_summary[name] = {"cut": t_opt, "eps_sig": es, "bkg_rej": br}
        print(f"  {name:<12}: opt cut = {t_opt:.4f} | eps_sig = {es:5.2f}% | bkg_rej = {br:6.2f}%")

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    ax = axes[0]
    ax.plot(thresholds, sig_classic / sig_classic.max(), label=f"S/sqrt(S+B) (opt={thresholds[idx_cl]:.3f})")
    ax.plot(thresholds, punzi_3 / punzi_3.max(), label=f"Punzi a=3 (opt={thresholds[idx_p3]:.3f})")
    ax.plot(thresholds, punzi_5 / punzi_5.max(), "--", label=f"Punzi a=5 (opt={thresholds[idx_p5]:.3f})")
    ax.plot(thresholds, eps_s, ":", color="gray", label="Signal efficiency")
    ax.set_xlabel("BDT cut threshold")
    ax.set_ylabel("Normalized FOM / Efficiency")
    ax.set_title(f"FOM scan (full range): {track}")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    mask_zoom = thresholds >= 0.80
    ax = axes[1]
    ax.plot(thresholds[mask_zoom], sig_classic[mask_zoom] / sig_classic.max(), label=f"S/sqrt(S+B) (opt={thresholds[idx_cl]:.4f})")
    ax.plot(thresholds[mask_zoom], punzi_3[mask_zoom] / punzi_3.max(), label=f"Punzi a=3 (opt={thresholds[idx_p3]:.4f})")
    ax.plot(thresholds[mask_zoom], punzi_5[mask_zoom] / punzi_5.max(), "--", label=f"Punzi a=5 (opt={thresholds[idx_p5]:.4f})")
    ax.axvline(thresholds[idx_p3], color="tab:orange", linestyle=":", alpha=0.8)
    ax.axvline(thresholds[idx_cl], color="tab:blue", linestyle=":", alpha=0.8)
    ax.set_xlabel("BDT cut threshold (zoom >= 0.80)")
    ax.set_ylabel("Normalized FOM")
    ax.set_title(f"FOM scan (zoom): {track}")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return fom_summary


def evaluate_oof_metrics(df_oof):
    """Liczy zbiorcze metryki OOF: AUC oraz wydajnosc sygnalu przy zadanej redukcji tla."""
    y = df_oof["target"].values
    p = df_oof["bdt_score"].values
    auc = float(roc_auc_score(y, p))
    fpr, tpr, _ = roc_curve(y, p)

    def eff_at_rej(rej):
        m = (1.0 - fpr) >= rej
        return float(100.0 * tpr[m].max()) if m.any() else 0.0

    return {
        "oof_auc": auc,
        "eff_at_95_rej": eff_at_rej(0.95),
        "eff_at_98_rej": eff_at_rej(0.98),
        "eff_at_99_rej": eff_at_rej(0.99),
        "eff_at_995_rej": eff_at_rej(0.995),
    }
