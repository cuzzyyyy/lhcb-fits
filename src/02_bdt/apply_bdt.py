import argparse
import sys
from pathlib import Path
import numpy as np
import uproot
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import (
    BDT_APPLY_JOBS as JOBS,
    BDT_OUTPUT_DIR,
    PROJECT_ROOT,
    bdt_model_path,
    opposite_parity,
)
from common.features import get_feature_cols, load_and_engineer

# galezie przepisywane do odchudzonego pliku pod RooFit / ciecia PID / weta masowe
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
    # prawda MC (tylko w plikach MC)
    "B_BKGCAT",
    "D_BKGCAT",
    "KS0_BKGCAT",
]


def apply_to_file(in_path, out_path, model_path, label, tree_name="DecayTree"):
    in_path = Path(in_path)
    out_path = Path(out_path)
    model_path = Path(model_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. liczymy cechy identycznie jak przy treningu (bez filtrowania B_M)
    df_feat = load_and_engineer(
        in_path, label=label, tree_name=tree_name, bkg_bm_min=None
    )
    feature_cols = get_feature_cols(df_feat)

    # 2. wczytujemy model z przeciwnego foldu i liczymy predykcje
    model = XGBClassifier()
    model.load_model(str(model_path))

    bdt_resp = model.predict_proba(df_feat[feature_cols])[:, 1].astype(np.float32)
    bdt_logit = model.predict(df_feat[feature_cols], output_margin=True).astype(
        np.float32
    )

    # 3. wczytujemy wybrane galezie do przepisania i dopisujemy wyniki BDT
    with uproot.open(str(in_path)) as fin:
        tree = fin[tree_name]
        available = set(tree.keys())
        cols_to_copy = [c for c in KEEP_BRANCHES if c in available]
        out_dict = tree.arrays(cols_to_copy, library="np")

    out_dict["BDT_response"] = bdt_resp
    out_dict["BDT_logit"] = bdt_logit

    with uproot.recreate(str(out_path)) as fout:
        fout[tree_name] = out_dict

    eff_90 = 100.0 * np.mean(bdt_resp >= 0.90)
    eff_94 = 100.0 * np.mean(bdt_resp >= 0.94)
    return len(bdt_resp), float(np.mean(bdt_resp)), eff_90, eff_94


def format_display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Aplikuje wytrenowane modele XGBoost (OOF) do n-tupli ROOT. "
            "Bez argumentow przetwarza wszystkie 8 domyslnych plikow sig/bkg (DD/LL x even/odd)."
        )
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        help="Opcjonalny pojedynczy plik .root (np. nowa probka MC tla fizycznego).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Sciezka wyjsciowa .root (domyslnie data/processed/01_bdt/<nazwa>_bdt.root).",
    )
    parser.add_argument(
        "--track",
        choices=["DD", "LL"],
        help="Kategoria sladow dla trybu --input (wymagane jesli nie podano --model).",
    )
    parser.add_argument(
        "--parity",
        choices=["even", "odd"],
        help="Parzystosc probki wejsciowej (skrypt automatycznie dobierze model z PRZECIWNEGO foldu).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        help="Jawna sciezka do pliku modelu .json (nadpisuje --track/--parity).",
    )
    parser.add_argument(
        "--tree",
        default="DecayTree",
        help="Nazwa drzewa w pliku ROOT (domyslnie: DecayTree).",
    )
    parser.add_argument(
        "--label",
        type=int,
        default=0,
        help="Pomocnicza etykieta dla load_and_engineer (domyslnie: 0).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.input is not None:
        if args.model is not None:
            model_p = args.model
        elif args.track and args.parity:
            model_p = bdt_model_path(args.track, opposite_parity(args.parity))
        else:
            raise SystemExit(
                "Blad: w trybie --input podaj (--track i --parity) albo --model."
            )

        out_p = args.output or (BDT_OUTPUT_DIR / f"{args.input.stem}_bdt.root")
        jobs = [(args.input, out_p, model_p, args.label)]
    else:
        BDT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        jobs = JOBS

    print("=" * 104)
    print(
        f"{'OUTPUT FILE':<44} | {'N':>7} | {'MEAN BDT':>8} | {'PASS>=0.90':>10} | {'PASS>=0.94':>10}"
    )
    print("-" * 104)
    for in_p, out_p, mod_p, lbl in jobs:
        n, mean_bdt, e90, e94 = apply_to_file(
            in_p, out_p, mod_p, lbl, tree_name=args.tree
        )
        disp = format_display_path(Path(out_p))
        print(f"{disp:<44} | {n:>7} | {mean_bdt:>8.4f} | {e90:>9.2f}% | {e94:>9.2f}%")
    print("=" * 104)
