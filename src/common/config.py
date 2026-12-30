"""Centralna konfiguracja sciezek i zbiorow danych dla analizy Bs -> Ds K*."""

from pathlib import Path

# Katalog glowny repozytorium (niezalezny od tego, skad odpalasz skrypt)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# --- Dane (.root) ---
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
RAW_MC_SIGNAL_DIR = RAW_DATA_DIR / "mc_signal"
RAW_DATA_2024_DIR = RAW_DATA_DIR / "data_2024"
RAW_MC_PHYS_BKG_DIR = RAW_DATA_DIR / "mc_phys_bkg"

PROCESSED_DATA_DIR = DATA_DIR / "processed"
BDT_OUTPUT_DIR = PROCESSED_DATA_DIR / "01_bdt"
SELECTED_DATA_DIR = PROCESSED_DATA_DIR / "02_selected"

# --- Wyniki (modele, wykresy, parametry fitow) ---
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = OUTPUT_DIR / "models"
FIT_PARAMS_DIR = OUTPUT_DIR / "fit_params"
PLOTS_DIR = OUTPUT_DIR / "plots"
SIGNAL_PLOTS_DIR = PLOTS_DIR / "signal_shapes"
BDT_PLOTS_DIR = PLOTS_DIR / "bdt"
PHYS_BKG_PLOTS_DIR = PLOTS_DIR / "phys_bkg"

# --- Zbiory MC sygnalu dla fitting.py ---
SIGNAL_MC_DATASETS = {
    "new": [
        {
            "id": "DD_even",
            "file": RAW_MC_SIGNAL_DIR / "sig_all_vars_DD_even.root",
            "tree": "DecayTree",
            "track": "DD",
            "subtag": "even",
        },
        {
            "id": "DD_odd",
            "file": RAW_MC_SIGNAL_DIR / "sig_all_vars_DD_odd.root",
            "tree": "DecayTree",
            "track": "DD",
            "subtag": "odd",
        },
        {
            "id": "LL_even",
            "file": RAW_MC_SIGNAL_DIR / "sig_all_vars_LL_even.root",
            "tree": "DecayTree",
            "track": "LL",
            "subtag": "even",
        },
        {
            "id": "LL_odd",
            "file": RAW_MC_SIGNAL_DIR / "sig_all_vars_LL_odd.root",
            "tree": "DecayTree",
            "track": "LL",
            "subtag": "odd",
        },
    ],
    "old": [
        {
            "id": "DD_magup",
            "file": RAW_MC_SIGNAL_DIR / "Bs_DsKstar_magup.root",
            "tree": "DD_KKpi/DecayTree",
            "track": "DD",
            "subtag": "magup",
        },
        {
            "id": "LL_magup",
            "file": RAW_MC_SIGNAL_DIR / "Bs_DsKstar_magup.root",
            "tree": "LL_KKpi/DecayTree",
            "track": "LL",
            "subtag": "magup",
        },
        {
            "id": "DD_magdown",
            "file": RAW_MC_SIGNAL_DIR / "Bs_DsKstar_magdown.root",
            "tree": "DD_KKpi/DecayTree",
            "track": "DD",
            "subtag": "magdown",
        },
        {
            "id": "LL_magdown",
            "file": RAW_MC_SIGNAL_DIR / "Bs_DsKstar_magdown.root",
            "tree": "LL_KKpi/DecayTree",
            "track": "LL",
            "subtag": "magdown",
        },
    ],
}

# --- Zbiory wejsciowe dla BDT (DD/LL x even/odd) ---
# DD i LL trenowane sa osobno, bo maja inna rozdzielczosc wierzcholka KS0 i inne rozklady IPCHI2
BDT_TRACK_CONFIGS = {
    "DD": {
        "even": {
            "sig": RAW_MC_SIGNAL_DIR / "sig_all_vars_DD_even.root",
            "bkg": RAW_DATA_2024_DIR / "bkg_sampled_all_vars_DD_2024_even.root",
        },
        "odd": {
            "sig": RAW_MC_SIGNAL_DIR / "sig_all_vars_DD_odd.root",
            "bkg": RAW_DATA_2024_DIR / "bkg_sampled_all_vars_DD_2024_odd.root",
        },
    },
    "LL": {
        "even": {
            "sig": RAW_MC_SIGNAL_DIR / "sig_all_vars_LL_even.root",
            "bkg": RAW_DATA_2024_DIR / "bkg_sampled_all_vars_LL_2024_even.root",
        },
        "odd": {
            "sig": RAW_MC_SIGNAL_DIR / "sig_all_vars_LL_odd.root",
            "bkg": RAW_DATA_2024_DIR / "bkg_sampled_all_vars_LL_2024_odd.root",
        },
    },
}


def opposite_parity(parity: str) -> str:
    """Zwraca przeciwny fold (even <-> odd) do bezstronnej oceny OOF."""
    if parity == "even":
        return "odd"
    if parity == "odd":
        return "even"
    raise ValueError(f"Nieznana parzystosc: {parity!r} (oczekiwano 'even' lub 'odd')")


def bdt_model_path(track: str, parity: str) -> Path:
    """Sciezka do zapisanego modelu XGBoost dla danej kategorii sladu i foldu."""
    return MODELS_DIR / f"{track}_{parity}_model.json"


# Domyslna lista zadan dla apply_bdt.py:
# (plik wejsciowy, plik wyjsciowy, model z PRZECIWNEGO foldu, etykieta klasy)
BDT_APPLY_JOBS = [
    (
        BDT_TRACK_CONFIGS[track][parity][sample_kind],
        BDT_OUTPUT_DIR / f"{sample_kind}_{track}_{parity}_bdt.root",
        bdt_model_path(track, opposite_parity(parity)),
        1 if sample_kind == "sig" else 0,
    )
    for track in ("DD", "LL")
    for sample_kind in ("sig", "bkg")
    for parity in ("even", "odd")
]
