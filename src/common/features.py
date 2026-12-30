"""Wspolny feature engineering i wczytywanie cech BDT z n-tupli ROOT."""

from pathlib import Path
import numpy as np
import pandas as pd
import uproot

# lista surowych galezi do wyciagniecia z DecayTree (oszczedza RAM i czas wzgledem wczytywania calego drzewa)
# celowo brak tu jakichkolwiek zmiennych prawdy MC (*_TRUE*, *_BKGCAT) i zmiennych PID
RAW_BRANCHES = [
    # masy wczytujemy TYLKO do kontroli korelacji i testu mass sculpting - nigdy nie wchodza do macierzy X
    "B_M",
    "D_M",
    # gotowe zmienne wyliczone juz wczesniej w n-tuplach
    "MIN_H_PT",
    "MAX_H_PROBNN_GHOST",
    "KS0_LOG_OWNPVVDRHO",
    "KS0_LOG_OWNPV_CHI2NDOF",
    "KS0_ETA",
    "MIN_Pi_KS0_PT",
    # kinematyka i geometria wierzcholka matki (Bs)
    "B_PT",
    "B_ENDV_CHI2NDOF",
    "B_OWNPV_IPCHI2",
    "B_OWNPV_FDCHI2",
    "B_OWNPV_DIRA",
    "B_MAXDOCACHI2",
    "B_DTF_PV_CHI2DOF",
    # geometria czastek posrednich (Ds i KS0) wzgledem wierzcholka rozpadu Bs (ORIVX)
    "D_PT",
    "D_ENDV_CHI2NDOF",
    "B_D_FDCHI2_ORIVX",
    "B_D_DIRA_ORIVX",
    "KS0_PT",
    "KS0_ENDV_CHI2NDOF",
    "B_KS0_FDCHI2_ORIVX",
    "B_KS0_DIRA_ORIVX",
    # kinematyka, jakosc i oderwanie od PV dla sladow potomnych
    "Pi_Bachelor_PT",
    "Pi_Bachelor_OWNPV_IPCHI2",
    "Pi_Bachelor_PROBNN_GHOST",
    "H1_OWNPV_IPCHI2",
    "H2_OWNPV_IPCHI2",
    "H3_OWNPV_IPCHI2",
]

NON_FEATURE_COLS = ("B_M", "D_M", "target")


def safe_log(arr):
    # rzutujemy na float64, zeby uniknac problemow z float32/int przy logarytmowaniu
    arr = np.asarray(arr, dtype=np.float64)
    # tworzymy tablice wynikowa wypelniona NaN o tym samym ksztalcie co wejscie
    out = np.full_like(arr, np.nan, dtype=np.float64)
    # logarytm liczymy TYLKO tam, gdzie arr > 0 (omijamy zera i wartosci bledne typu -999 bez RuntimeWarning)
    # wartosci <= 0 zostaja jako NaN - XGBoost podczas treningu sam uczy sie, w ktora galaz kierowac brakujace dane
    mask = arr > 0
    out[mask] = np.log(arr[mask])
    return out


def transform_dira(arr):
    # DIRA to cosinus kata miedzy pedem a wektorem lotu; dla prawdziwego Bs zbija sie w [0.9999, 1.0]
    # nieliniowa transformacja -sign(x)*ln(1-|x|) rozciaga okolice jedynki, ulatwiajac drzewom stabilne podzialy
    arr = np.asarray(arr, dtype=np.float64)
    # przycinamy |arr| do 1 - 1e-12, zeby nigdy nie policzyc ln(0) = -inf (np. gdy cosinus zaokraglil sie do 1.0)
    clipped = np.clip(np.abs(arr), 0.0, 1.0 - 1e-12)
    return -np.sign(arr) * np.log(1.0 - clipped)


def get_feature_cols(df):
    """Zwraca liste cech wejsciowych X (z jawnym wykluczeniem mas i targetu)."""
    return [c for c in df.columns if c not in NON_FEATURE_COLS]


def load_and_engineer(file_path, label, tree_name="DecayTree", bkg_bm_min=None):
    # context manager 'with' gwarantuje poprawne zamkniecie pliku .root po wyjsciu z bloku
    with uproot.open(str(Path(file_path))) as f:
        tree = f[tree_name]
        # sprawdzamy z gory, czy wszystkie wymagane galezie istnieja (fail-fast zamiast dziwnego bledu dalej)
        available = set(tree.keys())
        missing = [b for b in RAW_BRANCHES if b not in available]
        if missing:
            raise KeyError(f"brak galezi w {file_path}: {missing}")
        # wczytujemy tylko wybrane kolumny bezposrednio jako pandas DataFrame
        raw = tree.arrays(RAW_BRANCHES, library="pd")

    # jesli to tlo (label == 0) i podalismy dolny prog masy, odcinamy brudny poczatek sidebandu
    # reset_index(drop=True) porzadkuje indeksy 0..N-1 po usunieciu wierszy (wazne przy pozniejszym laczeniu kolumn)
    if label == 0 and bkg_bm_min is not None:
        raw = raw[raw["B_M"] >= bkg_bm_min].reset_index(drop=True)

    # budujemy czysty DataFrame z cechami wejsciowymi (dziedziczy indeks z raw)
    df = pd.DataFrame(index=raw.index)
    df["B_M"] = raw["B_M"]  # pomocnicza kolumna do kontroli korelacji / mass sculpting
    df["D_M"] = raw["D_M"]  # pomocnicza kolumna do kontroli korelacji z masa Ds
    df["target"] = label  # etykieta klasy: 1 = sygnal (MC), 0 = tlo (sideband danych)

    # 1. cechy, ktore juz maja rozsadne rozklady lub zostaly zlogarytmowane wczesniej
    df["MIN_H_PT"] = raw["MIN_H_PT"]
    df["MAX_H_PROBNN_GHOST"] = raw["MAX_H_PROBNN_GHOST"]
    df["KS0_LOG_OWNPVVDRHO"] = raw["KS0_LOG_OWNPVVDRHO"]
    df["KS0_LOG_OWNPV_CHI2NDOF"] = raw["KS0_LOG_OWNPV_CHI2NDOF"]
    df["KS0_ETA"] = raw["KS0_ETA"]
    df["MIN_Pi_KS0_PT"] = raw["MIN_Pi_KS0_PT"]
    df["B_PT"] = raw["B_PT"]
    df["D_PT"] = raw["D_PT"]
    df["KS0_PT"] = raw["KS0_PT"]
    df["Pi_Bachelor_PT"] = raw["Pi_Bachelor_PT"]
    df["Pi_Bachelor_PROBNN_GHOST"] = raw["Pi_Bachelor_PROBNN_GHOST"]

    # 2. zmienne chi2, IPCHI2 i FDCHI2 maja dlugie prawe ogony (od 0.1 do 10^5)
    # logarytm sciaga te ogony; drzewa sa teoretycznie niezmiennicze na monotoniczne transformacje,
    # ale w praktyce histogramowanie binow w XGBooscie (approx/hist) dziala duzo stabilniej po log
    df["log_B_ENDV_CHI2NDOF"] = safe_log(raw["B_ENDV_CHI2NDOF"])
    df["log_B_OWNPV_IPCHI2"] = safe_log(raw["B_OWNPV_IPCHI2"])
    df["log_B_OWNPV_FDCHI2"] = safe_log(raw["B_OWNPV_FDCHI2"])
    df["log_B_MAXDOCACHI2"] = safe_log(raw["B_MAXDOCACHI2"])
    df["log_B_DTF_PV_CHI2DOF"] = safe_log(raw["B_DTF_PV_CHI2DOF"])
    df["log_D_ENDV_CHI2NDOF"] = safe_log(raw["D_ENDV_CHI2NDOF"])
    df["log_B_D_FDCHI2_ORIVX"] = safe_log(raw["B_D_FDCHI2_ORIVX"])
    df["log_KS0_ENDV_CHI2NDOF"] = safe_log(raw["KS0_ENDV_CHI2NDOF"])
    df["log_B_KS0_FDCHI2_ORIVX"] = safe_log(raw["B_KS0_FDCHI2_ORIVX"])
    df["log_Pi_Bachelor_IPCHI2"] = safe_log(raw["Pi_Bachelor_OWNPV_IPCHI2"])

    # feature engineering: bierzemy NAJMNIEJSZE IPCHI2 sposrod trzech hadronow z Ds (H1, H2, H3)
    # fizyka: dla prawdziwego rozpadu Ds wszystkie 3 slady sa oderwane od PV, wiec nawet najslabszy (min) ma duze IPCHI2
    # w tle kombinatorycznym zwykle przynajmniej jeden slad leci z PV -> min jest blisko zera
    min_h_ipchi2 = np.minimum.reduce(
        [raw["H1_OWNPV_IPCHI2"], raw["H2_OWNPV_IPCHI2"], raw["H3_OWNPV_IPCHI2"]]
    )
    df["log_MIN_H_IPCHI2"] = safe_log(min_h_ipchi2)

    # 3. transformacje katowe DIRA dla Bs (wzgledem PV) oraz Ds i KS0 (wzgledem wierzcholka Bs)
    df["t_B_OWNPV_DIRA"] = transform_dira(raw["B_OWNPV_DIRA"])
    df["t_B_D_DIRA_ORIVX"] = transform_dira(raw["B_D_DIRA_ORIVX"])
    df["t_B_KS0_DIRA_ORIVX"] = transform_dira(raw["B_KS0_DIRA_ORIVX"])

    # na wszelki wypadek zamieniamy +/-inf na NaN, zeby nie wywalily korelacji ani wykresow
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    return df
