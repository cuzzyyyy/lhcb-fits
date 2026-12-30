"""Generuje zbiorcze wykresy wysokiej rozdzielczosci (300 DPI) do raportu LaTeX:
  1. pid_calibration_check.png : przesuniecie MC vs Dane 2024 w surowym PID_K vs PID_CUSTOM
  2. roc_evolution_DD.png / roc_evolution_LL.png : pelna ewolucja krzywych ROC od baseline do modelu finalnego
  3. ablation_delta_bars.png : wizualizacja dokladnych zyskow/strat (d@99% i d@99.5%) dla kazdej ablacji
"""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import uproot
from sklearn.metrics import roc_auc_score, roc_curve

SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(SRC_DIR / "02_bdt"))

from common.config import BDT_TRACK_CONFIGS as TRACK_CONFIGS, OUTPUT_DIR, PLOTS_DIR
from common.bdt_diagnostics import BKG_BM_MIN
from compare_bdt_models import eval_baseline_oof, eval_pid_oof, eval_twostage_oof

REPORT_PLOTS_DIR = PLOTS_DIR / "report"
TABLES_DIR = OUTPUT_DIR / "tables"


def make_pid_calibration_plot():
    """Pokazuje roznice miedzy surowym PID_K na pionach (efekt kalibracji MC vs Data 2024)
    a PID_CUSTOM (czysta separacja fizyczna na kaonach H1 i zgodnosc na pionach Pi_Bachelor)."""
    cfg = TRACK_CONFIGS["DD"]["even"]
    cols = ["B_M", "Pi_Bachelor_PID_K", "Pi_Bachelor_PID_CUSTOM", "H1_PID_CUSTOM"]
    ds = uproot.open(str(cfg["sig"]))["DecayTree"].arrays(cols, library="pd")
    db = uproot.open(str(cfg["bkg"]))["DecayTree"].arrays(cols, library="pd")
    db = db[db["B_M"] >= BKG_BM_MIN]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    # Panel 1: surowe Pi_Bachelor_PID_K
    ax = axes[0]
    bins = np.linspace(-100, 20, 50)
    ax.hist(ds["Pi_Bachelor_PID_K"], bins=bins, density=True, alpha=0.45, color="tab:blue", label="MC Sygnal (med=-45.2)")
    ax.hist(db["Pi_Bachelor_PID_K"], bins=bins, density=True, alpha=0.45, color="tab:red", label="Dane 2024 tlo (med=-15.9)")
    ax.set_xlabel("Pi_Bachelor_PID_K (surowe DLL)")
    ax.set_ylabel("Gestosc znormalizowana")
    ax.set_title("Pulapka: surowe PID_K na pionie\n(przesuniecie MC vs Dane!)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5)

    # Panel 2: Pi_Bachelor_PID_CUSTOM
    ax = axes[1]
    bins_c = np.linspace(0, 1, 40)
    ax.hist(ds["Pi_Bachelor_PID_CUSTOM"], bins=bins_c, density=True, alpha=0.45, color="tab:blue", label="MC Sygnal (med=0.986)")
    ax.hist(db["Pi_Bachelor_PID_CUSTOM"], bins=bins_c, density=True, alpha=0.45, color="tab:red", label="Dane 2024 tlo (med=0.984)")
    ax.set_yscale("log")
    ax.set_xlabel("Pi_Bachelor_PID_CUSTOM = PROBNN_PI*(1-PROBNN_K)")
    ax.set_ylabel("Gestosc (skala log)")
    ax.set_title("Bezpieczne: PID_CUSTOM na pionie\n(zgodny pik, czysta separacja ogona)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5)

    # Panel 3: H1_PID_CUSTOM (kaon)
    ax = axes[2]
    ax.hist(ds["H1_PID_CUSTOM"], bins=bins_c, density=True, alpha=0.45, color="tab:blue", label="MC Sygnal K (med=0.999)")
    ax.hist(db["H1_PID_CUSTOM"], bins=bins_c, density=True, alpha=0.45, color="tab:red", label="Dane 2024 tlo (med=0.171)")
    ax.set_yscale("log")
    ax.set_xlabel("H1_PID_CUSTOM = PROBNN_K*(1-PROBNN_PI)")
    ax.set_ylabel("Gestosc (skala log)")
    ax.set_title("Prawdziwa separacja fizyczna: kaon H1\n(W_dist = 1.23)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(REPORT_PLOTS_DIR / "pid_calibration_check.png", dpi=220)
    plt.close(fig)


def make_roc_evolution_plots():
    """Pelna ewolucja ROC: Baseline -> 2-stage+PID -> 1-stage+PID -> Final Logit Ensemble."""
    for trk in ("DD", "LL"):
        df_base = eval_baseline_oof(trk)
        df_pid = eval_pid_oof(trk)
        df_2s = eval_twostage_oof(trk, use_pid=True)
        df_fin = pd.read_csv(TABLES_DIR / f"oof_final_{trk}.csv")

        curves = [
            ("Baseline (bez PID, 25 cech)", df_base, "gray", "--", 1.8),
            ("2-stage + PID (2-fold)", df_2s, "tab:orange", "-.", 1.9),
            ("1-stage + PID (2-fold, 33 cechy)", df_pid, "tab:blue", "-", 2.0),
            ("FINAL Ensemble XGB+HGB (5-fold, 44 cechy)", df_fin, "tab:green", "-", 2.6),
        ]

        fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6))
        for label, df, color, ls, lw in curves:
            y, p = df["target"].values, df["bdt_score"].values
            fpr, tpr, _ = roc_curve(y, p)
            auc = roc_auc_score(y, p)
            axes[0].plot(tpr, 1.0 - fpr, color=color, linestyle=ls, linewidth=lw, label=f"{label} (AUC={auc:.4f})")
            axes[1].plot(tpr, 1.0 - fpr, color=color, linestyle=ls, linewidth=lw, label=f"{label} (AUC={auc:.4f})")

        axes[0].set_xlabel("Wydajnosc sygnalu (TPR)")
        axes[0].set_ylabel("Redukcja tla (1 - FPR)")
        axes[0].set_title(f"Ewolucja krzywych ROC (pelny zakres): {trk}")
        axes[0].grid(alpha=0.25)
        axes[0].legend(fontsize=8.5, loc="lower left")

        if trk == "DD":
            axes[1].set_xlim(0.75, 1.002)
            axes[1].set_ylim(0.95, 1.001)
        else:
            axes[1].set_xlim(0.90, 1.001)
            axes[1].set_ylim(0.98, 1.0005)
        axes[1].axhline(0.99, color="black", linestyle=":", alpha=0.55, label="99.0% redukcji tla")
        axes[1].axhline(0.995, color="crimson", linestyle=":", alpha=0.55, label="99.5% redukcji tla")
        axes[1].set_xlabel("Wydajnosc sygnalu (TPR)")
        axes[1].set_ylabel("Redukcja tla (1 - FPR)")
        axes[1].set_title(f"Ewolucja ROC — zblizenie na ogon wysokiej redukcji: {trk}")
        axes[1].grid(alpha=0.25)
        axes[1].legend(fontsize=8.0, loc="lower left")

        plt.tight_layout()
        plt.savefig(REPORT_PLOTS_DIR / f"roc_evolution_{trk}.png", dpi=220)
        plt.close(fig)


def make_ablation_bar_plot():
    """Slupkowy wykres zyskow/strat (d@99% i d@99.5% wzgledem BDT+PID) dla kazdego eksperymentu."""
    with open(TABLES_DIR / "summary_bdt_pid.json") as f:
        ref = json.load(f)
    with open(TABLES_DIR / "summary_bdt_final.json") as f:
        fin = json.load(f)

    entries = [
        ("Exp1: +KS0 ghost/chi2", "ablation_exp1_ks0_track_quality.json", None),
        ("Exp2: +Extra Bs/Ds topo", "ablation_exp2_extra_topology.json", None),
        ("Exp3: depth=4 + 15% val", "ablation_exp3_hyperparams.json", None),
        ("Exp4: Pruning (perm>=1e-4)", "ablation_exp4_pruning.json", None),
        ("Exp5: 5-fold CV", "ablation_exp5_5fold_cv.json", None),
        ("Exp6a: HistGBDT (sklearn)", "ablation_exp6_histgbdt.json", "histgbdt"),
        ("Exp6b: Ensemble XGB+HGB", "ablation_exp6_histgbdt.json", "ensemble_xgb_hgb"),
        ("Exp7: Combined XGB (5-fold)", "ablation_exp7_combined.json", None),
        ("FINAL: Logit Ens XGB+HGB", None, None),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), sharey=True)
    y_pos = np.arange(len(entries))
    bar_h = 0.36

    for ax_idx, trk in enumerate(("DD", "LL")):
        d99, d995, labels = [], [], []
        for label, fname, subk in entries:
            labels.append(label)
            if fname is None:
                m = fin[trk]
            else:
                with open(TABLES_DIR / fname) as f:
                    d = json.load(f)
                m = d[subk][trk] if subk else d[trk]
            d99.append(m["eff_at_99_rej"] - ref[trk]["eff_at_99_rej"])
            d995.append(m["eff_at_995_rej"] - ref[trk]["eff_at_995_rej"])

        ax = axes[ax_idx]
        bars1 = ax.barh(y_pos - bar_h / 2, d99, height=bar_h, color="steelblue", label="d(eps_sig @ 99% rej) [pp]")
        bars2 = ax.barh(y_pos + bar_h / 2, d995, height=bar_h, color="darkorange", alpha=0.9, label="d(eps_sig @ 99.5% rej) [pp]")
        ax.axvline(0.0, color="black", linewidth=1.0)
        ax.axhline(len(entries) - 2.5, color="gray", linestyle="--", alpha=0.5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=9.5)
        ax.invert_yaxis()
        ax.set_xlabel("Zmiana wydajnosci sygnalu wzgledem BDT+PID [pp]")
        ax.set_title(f"Testy ablacyjne i model finalny: {trk}")
        ax.margins(x=0.18)
        ax.grid(axis="x", alpha=0.25)
        ax.legend(fontsize=8.5, loc="lower right")

        for b in list(bars1) + list(bars2):
            w = b.get_width()
            offset = 0.08 if w >= 0 else -0.08
            ha = "left" if w >= 0 else "right"
            ax.text(w + offset, b.get_y() + b.get_height() / 2, f"{w:+.2f}", va="center", ha=ha, fontsize=7.5)

    plt.tight_layout()
    plt.savefig(REPORT_PLOTS_DIR / "ablation_delta_bars.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    REPORT_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    make_pid_calibration_plot()
    make_roc_evolution_plots()
    make_ablation_bar_plot()
    print("Report plots generated cleanly in:", REPORT_PLOTS_DIR)
