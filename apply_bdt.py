import os
import numpy as np
import uproot
from xgboost import XGBClassifier
from train_bdt import load_and_engineer

os.makedirs("bdt_output", exist_ok=True)

# pary (plik wejsciowy, plik wyjsciowy, model z PRZECIWNEGO foldu!)
JOBS = [
    # --- DD ---
    (
        "sig_all_vars_DD_even.root",
        "bdt_output/sig_DD_even_bdt.root",
        "bdt_models/DD_odd_model.json",
        1,
    ),
    (
        "sig_all_vars_DD_odd.root",
        "bdt_output/sig_DD_odd_bdt.root",
        "bdt_models/DD_even_model.json",
        1,
    ),
    (
        "bkg_sampled_all_vars_DD_2024_even.root",
        "bdt_output/bkg_DD_even_bdt.root",
        "bdt_models/DD_odd_model.json",
        0,
    ),
    (
        "bkg_sampled_all_vars_DD_2024_odd.root",
        "bdt_output/bkg_DD_odd_bdt.root",
        "bdt_models/DD_even_model.json",
        0,
    ),
    # --- LL ---
    (
        "sig_all_vars_LL_even.root",
        "bdt_output/sig_LL_even_bdt.root",
        "bdt_models/LL_odd_model.json",
        1,
    ),
    (
        "sig_all_vars_LL_odd.root",
        "bdt_output/sig_LL_odd_bdt.root",
        "bdt_models/LL_even_model.json",
        1,
    ),
    (
        "bkg_sampled_all_vars_LL_2024_even.root",
        "bdt_output/bkg_LL_even_bdt.root",
        "bdt_models/LL_odd_model.json",
        0,
    ),
    (
        "bkg_sampled_all_vars_LL_2024_odd.root",
        "bdt_output/bkg_LL_odd_bdt.root",
        "bdt_models/LL_even_model.json",
        0,
    ),
]

# galezie przepisywane do odchudzonego pliku pod RooFit / ciecia PID
# jesli danej galezi nie ma w pliku (np. B_BKGCAT w danych), skrypt ja automatycznie pominie
KEEP_BRANCHES = [
    "EVENTNUMBER",
    "RUNNUMBER",
    # masy i DTF
    "B_M",
    "D_M",
    "KS0_M",
    "B_M_K0Pi",
    "B_DTF_MASS",
    "B_DTF_MASS_MASS",
    "B_DTF_PV_MASS",
    "B_DTF_MASS_PV_MASS",
    "B_DTF_PV_CHI2DOF",
    # PID i ID hadronow (do cieci PID i wet masowych)
    "H1_PARTICLE_ID",
    "H1_PID_K",
    "H1_PID_P",
    "H1_PROBNN_K",
    "H1_PROBNN_PI",
    "H1_PROBNN_P",
    "H2_PARTICLE_ID",
    "H2_PID_K",
    "H2_PID_P",
    "H2_PROBNN_K",
    "H2_PROBNN_PI",
    "H2_PROBNN_P",
    "H3_PARTICLE_ID",
    "H3_PID_K",
    "H3_PID_P",
    "H3_PROBNN_K",
    "H3_PROBNN_PI",
    "H3_PROBNN_P",
    "Pi_Bachelor_PID_K",
    "Pi_Bachelor_PID_P",
    "Pi_Bachelor_PROBNN_PI",
    "Pi_Bachelor_PROBNN_K",
    # prawda MC (tylko w plikach sig)
    "B_BKGCAT",
    "D_BKGCAT",
    "KS0_BKGCAT",
]


def apply_to_file(in_path, out_path, model_path, label, tree_name="DecayTree"):
    # 1. liczymy cechy identycznie jak przy treningu (bez filtrowania B_M)
    df_feat = load_and_engineer(
        in_path, label=label, tree_name=tree_name, bkg_bm_min=None
    )
    feature_cols = [c for c in df_feat.columns if c not in ("B_M", "D_M", "target")]

    # 2. wczytujemy model z przeciwnego foldu i liczymy predykcje
    model = XGBClassifier()
    model.load_model(model_path)

    bdt_resp = model.predict_proba(df_feat[feature_cols])[:, 1].astype(np.float32)
    bdt_logit = model.predict(df_feat[feature_cols], output_margin=True).astype(
        np.float32
    )

    # 3. wczytujemy wybrane galezie do przepisania i dopisujemy wyniki BDT
    with uproot.open(in_path) as fin:
        tree = fin[tree_name]
        available = set(tree.keys())
        cols_to_copy = [c for c in KEEP_BRANCHES if c in available]
        out_dict = tree.arrays(cols_to_copy, library="np")

    out_dict["BDT_response"] = bdt_resp
    out_dict["BDT_logit"] = bdt_logit

    with uproot.recreate(out_path) as fout:
        fout[tree_name] = out_dict

    eff_90 = 100.0 * np.mean(bdt_resp >= 0.90)
    eff_94 = 100.0 * np.mean(bdt_resp >= 0.94)
    return len(bdt_resp), float(np.mean(bdt_resp)), eff_90, eff_94


if __name__ == "__main__":
    print("=" * 94)
    print(
        f"{'OUTPUT FILE':<34} | {'N':>7} | {'MEAN BDT':>8} | {'PASS>=0.90':>10} | {'PASS>=0.94':>10}"
    )
    print("-" * 94)
    for in_p, out_p, mod_p, lbl in JOBS:
        n, mean_bdt, e90, e94 = apply_to_file(in_p, out_p, mod_p, lbl)
        print(f"{out_p:<34} | {n:>7} | {mean_bdt:>8.4f} | {e90:>9.2f}% | {e94:>9.2f}%")
    print("=" * 94)
