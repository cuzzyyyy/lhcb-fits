# LHCb — analiza rozpadu $B_s^0 \to D_s^\mp K^{*\pm}$

Repozytorium kodu do modelowania sygnału MC, selekcji GBDT oraz badania teł fizycznych dla kaskadowego rozpadu mezonu $B_s^0$ (kategorie śladów `DD`/`LL`, podział `even`/`odd`).

## Struktura projektu

- `data/` *(poza gitem)*
  - `raw/mc_signal/` — surowe n-tuple MC sygnału (`sig_all_vars_*.root`, `Bs_DsKstar_mag*.root`)
  - `raw/data_2024/` — próbki danych (sidebandy `bkg_sampled_all_vars_*.root`)
  - `raw/mc_phys_bkg/` — miejsce na próbki MC teł fizycznych (mis-ID, partially reconstructed)
  - `processed/01_bdt/` — n-tuple po dodaniu gałęzi `BDT_response` i `BDT_logit`
  - `processed/02_selected/` — miejsce na n-tuple po cięciach BDT + PID + wetach masowych
- `src/`
  - `common/config.py` — centralne ścieżki (`PROJECT_ROOT`, `DATA_DIR`, `OUTPUT_DIR`) i mapy zbiorów
  - `common/features.py` — wspólny feature engineering (`load_and_engineer`, `RAW_BRANCHES`)
  - `01_signal_shapes/fitting.py` — automatyczne dopasowania kształtów MC sygnału w RooFit
  - `02_bdt/train_bdt.py` — trening bazowego 2-fold GBDT (XGBoost, bez PID), diagnostyka, mass sculpting i skan FOM
  - `02_bdt/train_bdt_pid.py` — 2-fold GBDT z cechami PID (`*_PID_CUSTOM`, `*_PROBNN_P`) + ranking cech (Wasserstein, Gain, F-score, Permutation AUC)
  - `02_bdt/train_bdt_twostage.py` — dwuetapowy GBDT (Etap 1: `Ds -> KKpi` na sidebandach `D_M`, Etap 2: `Bs -> Ds K*` z `BDT1_logit` jako zmienną)
  - `02_bdt/train_bdt_final.py` — finalny model 5-fold (`EVENTNUMBER % 5`), 44 cechy, logit ensemble (`XGBoost + HistGradientBoosting`)
  - `02_bdt/compare_bdt_models.py` — zbiorcze porównanie ROC i tabeli metryk dla wszystkich wariantów BDT
  - `02_bdt/make_report_plots.py` — generowanie wykresów publikacyjnych (300/220 DPI) do raportu
  - `02_bdt/experiments/` — kontrolowane testy ablacyjne (`exp1`–`exp7`) oraz `summarize_ablations.py`
  - `02_bdt/apply_bdt.py` — aplikacja wytrenowanych modeli OOF do n-tupli (domyślne 8 plików lub dowolny pojedynczy plik przez `--input`)
  - `03_phys_bkg/` — etap badania teł fizycznych (PID, weta masowe, szablony)
  - `04_mass_fit/` — finalny fit masy (sygnał + tło kombinatoryczne + tła fizyczne)
- `outputs/` *(poza gitem)* — wytrenowane modele (`models/`), parametry fitów (`fit_params/`) i wykresy (`plots/`)
- `docs/` *(poza gitem)* — noty LHCb, materiały referencyjne i przykładowe notebooki
- `archive/` — starsze skrypty prototypowe (`legacy_scripts/`) i wcześniejsze wykresy (`legacy_plots/`)

## Uruchamianie

Skrypty korzystają ze ścieżek względem katalogu głównego repozytorium (`src/common/config.py`), więc można je uruchamiać z dowolnego folderu:

```bash
# 1. Dopasowanie kształtów MC sygnału
python3 src/01_signal_shapes/fitting.py B hypatia_tails

# 2. Trening GBDT (DD/LL x even/odd)
python3 src/02_bdt/train_bdt.py

# 3. Aplikacja GBDT na wszystkie domyślne pliki (sig/bkg)
python3 src/02_bdt/apply_bdt.py

# 3b. Aplikacja GBDT na nową próbkę MC tła fizycznego (automatycznie dobiera model z przeciwnego foldu)
python3 src/02_bdt/apply_bdt.py -i data/raw/mc_phys_bkg/moj_plik.root --track DD --parity even
```

Środowisko Conda zdefiniowane jest w `root_env.yml`.
