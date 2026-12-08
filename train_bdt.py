import os
import numpy as np
import pandas as pd
import uproot
import matplotlib.pyplot as plt
from scipy.stats import (
    ks_2samp,
)  # dwuprobkowy test Kolmogorowa-Smirnowa (bada zgodnosc ksztaltu dwoch rozkladow)
from sklearn.metrics import roc_auc_score, roc_curve  # krzywa ROC i pole pod nia (AUC)
from xgboost import XGBClassifier  # implementacja Gradient Boosted Decision Trees

# tworzymy foldery na wykresy i zapisane modele; exist_ok=True nie rzuca bledu jesli juz istnieja
os.makedirs("bdt_plots", exist_ok=True)
os.makedirs("bdt_models", exist_ok=True)

# dolna granica czystego sidebandu tla [MeV]
# odcinamy rejon 5417-5480 MeV, gdzie siedza jeszcze tla fizyczne (mis-ID) i ogon sygnalu
BKG_BM_MIN = 5480.0

# slownik mapujacy kategorie sladow (DD/LL) i parzystosc (even/odd) na konkretne pliki .root
# DD i LL trenowane sa osobno, bo maja inna rozdzielczosc wierzcholka KS0 i inne rozklady IPCHI2
TRACK_CONFIGS = {
    "DD": {
        "even": {
            "sig": "sig_all_vars_DD_even.root",
            "bkg": "bkg_sampled_all_vars_DD_2024_even.root",
        },
        "odd": {
            "sig": "sig_all_vars_DD_odd.root",
            "bkg": "bkg_sampled_all_vars_DD_2024_odd.root",
        },
    },
    "LL": {
        "even": {
            "sig": "sig_all_vars_LL_even.root",
            "bkg": "bkg_sampled_all_vars_LL_2024_even.root",
        },
        "odd": {
            "sig": "sig_all_vars_LL_odd.root",
            "bkg": "bkg_sampled_all_vars_LL_2024_odd.root",
        },
    },
}

# robocze estymacje liczby zdarzen sygnalu (S) i tla (B) w oknie sygnalowym PRZED cieciem BDT
# potrzebne wylacznie do skanu FOM - bez realistycznego stosunku S/B optymalny prog ciecia bedzie zafalszowany
EXPECTED_YIELDS = {
    "DD": {"n_sig": 500.0, "n_bkg": 15000.0},
    "LL": {"n_sig": 500.0, "n_bkg": 10000.0},
}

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


def load_and_engineer(file_path, label, tree_name="DecayTree", bkg_bm_min=None):
    # context manager 'with' gwarantuje poprawne zamkniecie pliku .root po wyjsciu z bloku
    with uproot.open(file_path) as f:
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


def print_mass_correlations(df, feature_cols, tag):
    # sprawdzamy liniowa korelacje Pearsona kazdej cechy z B_M i D_M OSOBNO dla sygnalu i tla
    # rozdzielenie jest kluczowe: polaczone sig+bkg mialoby sztuczna korelacje, bo sig i bkg leza w innych masach
    print(
        f"\n--- korelacje cech z B_M i D_M ({tag}, bkg B_M >= {BKG_BM_MIN:.0f} MeV) ---"
    )
    print(
        f"{'FEATURE':<28} | {'r(B_M) sig':>10} | {'r(B_M) bkg':>10} | {'r(D_M) sig':>10}"
    )
    print("-" * 68)
    sig = df[df["target"] == 1]
    bkg = df[df["target"] == 0]
    for col in feature_cols:
        # pandas .corr() automatycznie ignoruje pary z NaN
        r_b_sig = sig[col].corr(sig["B_M"])
        r_b_bkg = bkg[col].corr(bkg["B_M"])
        r_d_sig = sig[col].corr(sig["D_M"])
        # rygorystyczny prog ostrzegawczy 5% (|r| > 0.05) - flaguje potencjalne rzezbienie masy
        flag = (
            "  <-- UWAGA"
            if max(abs(r_b_sig), abs(r_b_bkg), abs(r_d_sig)) > 0.05
            else ""
        )
        print(
            f"{col:<28} | {r_b_sig:>10.3f} | {r_b_bkg:>10.3f} | {r_d_sig:>10.3f}{flag}"
        )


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
):
    # plansza 2x2: (0,0) overtraining log Y, (0,1) overtraining logit, (1,0) ROC, (1,1) feature importance
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))

    # --- 1. Overtraining check: prawdopodobienstwo [0, 1] w skali LOG Y ---
    # 41 krawedzi = 40 rownych binow szerokosci 0.025; centers to srodki binow do rysowania kropek testowych
    bins_p = np.linspace(0, 1, 41)
    centers_p = 0.5 * (bins_p[:-1] + bins_p[1:])

    # rozbijamy predykcje na sygnal i tlo dla zbioru treningowego i testowego
    sig_tr, bkg_tr = p_train[y_train == 1], p_train[y_train == 0]
    sig_te, bkg_te = p_test[y_test == 1], p_test[y_test == 0]

    # test KS sprawdza hipoteze zerowa, ze probka train i test pochodza z tego samego rozkladu
    # niskie p-value (< 0.05) sygnalizuje mozliwe przeuczenie (choć przy N~30k test KS jest bardzo czuly)
    ks_sig = ks_2samp(sig_tr, sig_te).pvalue
    ks_bkg = ks_2samp(bkg_tr, bkg_te).pvalue

    ax = axes[0, 0]
    # density=True normalizuje pole pod histogramem do 1, zeby mozna bylo porownywac rozne liczebnosci klas
    ax.hist(
        sig_tr,
        bins=bins_p,
        density=True,
        alpha=0.35,
        color="tab:blue",
        label="Sig (train)",
    )
    ax.hist(
        bkg_tr,
        bins=bins_p,
        density=True,
        alpha=0.35,
        color="tab:red",
        label="Bkg (train)",
    )

    # dla zbioru testowego liczymy gestosc recznie przez np.histogram i rysujemy jako punkty na srodkach binow
    h_sig_te, _ = np.histogram(sig_te, bins=bins_p, density=True)
    h_bkg_te, _ = np.histogram(bkg_te, bins=bins_p, density=True)
    ax.plot(
        centers_p,
        h_sig_te,
        "o",
        markersize=3.5,
        color="navy",
        label=f"Sig (test) KS p={ks_sig:.2f}",
    )
    ax.plot(
        centers_p,
        h_bkg_te,
        "o",
        markersize=3.5,
        color="darkred",
        label=f"Bkg (test) KS p={ks_bkg:.2f}",
    )
    # skala logarytmiczna na Y odslania ogony miedzy 0.1 a 0.9, ktore na skali liniowej sa splaszczone do zera
    ax.set_yscale("log")
    ax.set_ylim(1e-2, 1e2)
    ax.set_xlabel("BDT response (probability)")
    ax.set_ylabel("Density (log scale)")
    ax.set_title(f"Overtraining (log Y): {run_tag}")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    # --- 2. Overtraining check: surowy LOGIT (output_margin=True) ---
    # logit = suma wag lisci przed funkcja sigmoidalna, czyli ln(p / (1-p))
    # rozciaga ekstremalnie zbite piki przy p=0 i p=1, wiec tu najlepiej widac realne przeuczenie
    msig_tr, mbkg_tr = m_train[y_train == 1], m_train[y_train == 0]
    msig_te, mbkg_te = m_test[y_test == 1], m_test[y_test == 0]

    # zakres osi X wyznaczamy percentylami 0.5% - 99.5%, zeby pojedyncze outliery nie rozjechaly wykresu
    lo = np.percentile(np.concatenate([m_train, m_test]), 0.5)
    hi = np.percentile(np.concatenate([m_train, m_test]), 99.5)
    bins_m = np.linspace(lo, hi, 45)
    centers_m = 0.5 * (bins_m[:-1] + bins_m[1:])

    ax = axes[0, 1]
    ax.hist(
        msig_tr,
        bins=bins_m,
        density=True,
        alpha=0.35,
        color="tab:blue",
        label="Sig (train)",
    )
    ax.hist(
        mbkg_tr,
        bins=bins_m,
        density=True,
        alpha=0.35,
        color="tab:red",
        label="Bkg (train)",
    )

    hm_sig_te, _ = np.histogram(msig_te, bins=bins_m, density=True)
    hm_bkg_te, _ = np.histogram(mbkg_te, bins=bins_m, density=True)
    ax.plot(centers_m, hm_sig_te, "o", markersize=3.5, color="navy", label="Sig (test)")
    ax.plot(
        centers_m, hm_bkg_te, "o", markersize=3.5, color="darkred", label="Bkg (test)"
    )
    ax.set_xlabel("BDT raw margin (logit)")
    ax.set_ylabel("Density")
    ax.set_title(f"Overtraining (logit): {run_tag}")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    # --- 3. Krzywa ROC (konwencja HEP: Signal efficiency vs Background rejection = 1 - FPR) ---
    ax = axes[1, 0]
    # roc_curve zwraca FPR (odsetek tla przechodzacego ciecie) i TPR (wydajnosc sygnalu) dla wszystkich progow
    fpr_tr, tpr_tr, _ = roc_curve(y_train, p_train)
    fpr_te, tpr_te, _ = roc_curve(y_test, p_test)
    # AUC = 1.0 to idealna separacja, 0.5 to rzut moneta; duza roznica AUC_TR - AUC_TE oznacza przeuczenie
    auc_tr = roc_auc_score(y_train, p_train)
    auc_te = roc_auc_score(y_test, p_test)

    ax.plot(tpr_tr, 1.0 - fpr_tr, "--", label=f"Train AUC = {auc_tr:.4f}")
    ax.plot(tpr_te, 1.0 - fpr_te, "-", linewidth=2, label=f"Test AUC = {auc_te:.4f}")
    ax.set_xlabel("Signal efficiency (TPR)")
    ax.set_ylabel("Background rejection (1 - FPR)")
    ax.set_title(f"ROC curve: {run_tag}")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)

    # --- 4. Top 12 najwazniejszych cech (domyslnie w XGBClassifier to sredni 'gain' na podzialach) ---
    ax = axes[1, 1]
    # argsort sortuje rosnaco i zwraca indeksy; [-12:] bierze 12 najwiekszych (najwazniejsza na gorze barh)
    order = np.argsort(importances)[-12:]
    ax.barh([feature_cols[i] for i in order], importances[order], color="steelblue")
    ax.set_xlabel("Feature importance (gain)")
    ax.set_title(f"Top 12 features: {run_tag}")

    plt.tight_layout()
    plt.savefig(f"bdt_plots/diag_{run_tag}.png", dpi=150)
    plt.close(
        fig
    )  # zamykamy figure, zeby nie zasmiecac pamieci przy kolejnych iteracjach

    return auc_tr, auc_te, ks_sig, ks_bkg


def plot_mass_sculpting(df_oof, track):
    """Sprawdza, czy ciecia na BDT (OOF) deformuja ksztalt B_M w czystym sidebandzie (>= BKG_BM_MIN)."""
    # bierzemy tylko tlo z czystego sidebandu ocenione out-of-fold (bez wycieku z treningu)
    bkg = df_oof[(df_oof["target"] == 0) & (df_oof["B_M"] >= BKG_BM_MIN)]
    m_all = bkg["B_M"].values
    s_all = bkg["bdt_score"].values
    # jedna zbiorcza liczba mowiaca, czy wyzszy wynik BDT faworyzuje nizsze/wyzsze masy B
    r_bm_bdt = bkg["B_M"].corr(bkg["bdt_score"])

    cuts = [0.0, 0.5, 0.8, 0.9, 0.95]
    # 18 krawedzi = 17 binow po ok. 10 MeV w zakresie [5480, 5650] MeV
    bins = np.linspace(BKG_BM_MIN, m_all.max(), 18)
    centers = 0.5 * (bins[:-1] + bins[1:])

    # uklad dwoch wykresow ze wspolna osia X: gora (gestosci) wyzsza w stosunku 3 : 1.2 od dolu (iloraz)
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(9, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1.2]}
    )

    # rozklad referencyjny bez zadnego ciecia BDT
    h_ref, _ = np.histogram(m_all, bins=bins, density=True)

    print(
        f"\n--- Mass sculpting check w czystym sidebandzie B_M >= {BKG_BM_MIN:.0f} MeV "
        f"({track}, OOF | r(B_M, BDT) = {r_bm_bdt:.4f}) ---"
    )
    for cut in cuts:
        mask = s_all >= cut
        m_cut = m_all[mask]
        n_surv = len(m_cut)
        # zabezpieczenie przed rysowaniem bezsensownie zaszumionego histogramu z garstki zdarzen
        if n_surv < 40:
            print(
                f"  BDT >= {cut:.2f}: za malo zdarzen tla ({n_surv}), pomijam na wykresie"
            )
            continue

        # porownujemy ksztalt masy B po cieciu z ksztaltem przed cieciem (jesli BDT nie rzezbi, p powinno byc wysokie)
        ks_p = 1.0 if cut == 0.0 else ks_2samp(m_all, m_cut).pvalue
        print(
            f"  BDT >= {cut:.2f}: N_bkg = {n_surv:>6} ({100.0*n_surv/len(m_all):5.2f}%) | "
            f"KS p vs no-cut = {ks_p:.3f}"
        )

        # znormalizowany histogram + surowe zliczenia potrzebne do wyznaczenia bledow statystycznych
        h_cut, _ = np.histogram(m_cut, bins=bins, density=True)
        counts_raw, _ = np.histogram(m_cut, bins=bins)
        bin_w = bins[1] - bins[0]
        # blad poissona sqrt(N_i) przeskalowany tym samym czynnikiem (1 / (N_tot * bin_w)) co density=True
        # np.maximum(counts_raw, 1) zapobiega zerowym slupkom bledu w pustych binach
        err_dens = np.sqrt(np.maximum(counts_raw, 1)) / (n_surv * bin_w)

        lbl = (
            f"No cut (N={n_surv})"
            if cut == 0.0
            else f"BDT >= {cut:.2f} (N={n_surv}, KS p={ks_p:.2f})"
        )
        lw = 2.2 if cut == 0.0 else 1.5
        # step(..., where="mid") rysuje schodki histogramu wycentrowane na srodkach binow
        ax_top.step(centers, h_cut, where="mid", linewidth=lw, label=lbl)

        # w dolnym panelu rysujemy iloraz Cut / No cut (idealny brak rzezbienia = plaska linia na 1.0)
        if cut > 0.0:
            # np.divide z where=h_ref>0 chroni przed dzieleniem przez zero w pustych binach referencji
            ratio = np.divide(
                h_cut, h_ref, out=np.full_like(h_cut, np.nan), where=h_ref > 0
            )
            ratio_err = np.divide(
                err_dens, h_ref, out=np.zeros_like(err_dens), where=h_ref > 0
            )
            ax_bot.errorbar(
                centers,
                ratio,
                yerr=ratio_err,
                fmt="o-",
                markersize=3,
                linewidth=1,
                label=f">={cut:.2f}",
            )

    ax_top.set_ylabel("Normalized density")
    ax_top.set_title(
        f"Mass sculpting check (B_M >= {BKG_BM_MIN:.0f} MeV, OOF): {track} | r(B_M, BDT)={r_bm_bdt:.3f}"
    )
    ax_top.grid(alpha=0.25)
    ax_top.legend(fontsize=8)

    ax_bot.axhline(1.0, color="black", linestyle="--", linewidth=1)
    ax_bot.set_ylim(0.4, 1.6)
    ax_bot.set_xlabel("B_M [MeV]")
    ax_bot.set_ylabel("Cut / No cut")
    ax_bot.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(f"bdt_plots/sculpting_{track}.png", dpi=150)
    plt.close(fig)


def plot_fom_scan(df_oof, track):
    """Skanuje prog ciecia BDT (OOF) dla Punzi FOM (a=3, a=5) oraz S/sqrt(S+B)."""
    # wyciagamy wektory odpowiedzi BDT dla sygnalu i tla (wszystko OOF)
    sig_scores = df_oof.loc[df_oof["target"] == 1, "bdt_score"].values
    bkg_scores = df_oof.loc[df_oof["target"] == 0, "bdt_score"].values

    n_sig_exp = EXPECTED_YIELDS[track]["n_sig"]
    n_bkg_exp = EXPECTED_YIELDS[track]["n_bkg"]

    # dwustrefowa siatka progow: co 0.01 od 0 do 0.90 i bardzo gesto (200 pkt) w [0.90, 0.998], gdzie siedzi maksimum
    # np.unique usuwa zduplikowane 0.90 na styku obu przedzialow
    thresholds = np.unique(
        np.concatenate([np.linspace(0.0, 0.90, 91), np.linspace(0.90, 0.998, 200)])
    )

    # srednia z maski logicznej (bool) to po prostu ulamek zdarzen przechodzacych prog t (wydajnosc eps_s i eps_b)
    eps_s = np.array([(sig_scores >= t).mean() for t in thresholds])
    eps_b = np.array([(bkg_scores >= t).mean() for t in thresholds])

    # przeskalowanie wydajnosci do oczekiwanych liczb zdarzen w oknie sygnalowym
    S = n_sig_exp * eps_s
    B = n_bkg_exp * eps_b

    # 1. klasyczna istotnosc statystyczna S / sqrt(S + B) (dobra gdy znasz realne S i B)
    sig_classic = np.divide(S, np.sqrt(S + B), out=np.zeros_like(S), where=(S + B) > 0)
    # 2. Punzi FOM = eps_s / (a/2 + sqrt(B)) - nie wymaga znajomosci S, optymalizuje pod odkrycie z istotnoscia a-sigma
    punzi_3 = eps_s / (3.0 / 2.0 + np.sqrt(B))
    punzi_5 = eps_s / (5.0 / 2.0 + np.sqrt(B))

    # indeksy progow maksymalizujacych kazda z trzech metryk
    idx_cl = int(np.argmax(sig_classic))
    idx_p3 = int(np.argmax(punzi_3))
    idx_p5 = int(np.argmax(punzi_5))

    print(
        f"\n--- FOM scan ({track}, OOF | robocze N_sig={n_sig_exp:.0f}, N_bkg={n_bkg_exp:.0f}) ---"
    )
    for name, idx in [
        ("S/sqrt(S+B)", idx_cl),
        ("Punzi (a=3)", idx_p3),
        ("Punzi (a=5)", idx_p5),
    ]:
        t_opt = thresholds[idx]
        print(
            f"  {name:<12}: opt cut = {t_opt:.4f} | "
            f"eps_sig = {100*eps_s[idx]:5.2f}% | bkg_rej = {100*(1-eps_b[idx]):6.2f}%"
        )

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    # panel lewy: pelny zakres [0, 1]; dzielimy kazda krzywa przez jej maksimum, zeby zmiescily sie na jednej osi Y [0, 1]
    ax = axes[0]
    ax.plot(
        thresholds,
        sig_classic / sig_classic.max(),
        label=f"S/sqrt(S+B) (opt={thresholds[idx_cl]:.3f})",
    )
    ax.plot(
        thresholds,
        punzi_3 / punzi_3.max(),
        label=f"Punzi a=3 (opt={thresholds[idx_p3]:.3f})",
    )
    ax.plot(
        thresholds,
        punzi_5 / punzi_5.max(),
        "--",
        label=f"Punzi a=5 (opt={thresholds[idx_p5]:.3f})",
    )
    ax.plot(thresholds, eps_s, ":", color="gray", label="Signal efficiency")
    ax.set_xlabel("BDT cut threshold")
    ax.set_ylabel("Normalized FOM / Efficiency")
    ax.set_title(f"FOM scan (full range): {track}")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    # panel prawy: zblizenie na wysokie progi (>= 0.80), zeby ocenic czy maksimum to gladkie plateau czy poszarpany szum
    mask_zoom = thresholds >= 0.80
    ax = axes[1]
    ax.plot(
        thresholds[mask_zoom],
        sig_classic[mask_zoom] / sig_classic.max(),
        label=f"S/sqrt(S+B) (opt={thresholds[idx_cl]:.4f})",
    )
    ax.plot(
        thresholds[mask_zoom],
        punzi_3[mask_zoom] / punzi_3.max(),
        label=f"Punzi a=3 (opt={thresholds[idx_p3]:.4f})",
    )
    ax.plot(
        thresholds[mask_zoom],
        punzi_5[mask_zoom] / punzi_5.max(),
        "--",
        label=f"Punzi a=5 (opt={thresholds[idx_p5]:.4f})",
    )
    ax.axvline(thresholds[idx_p3], color="tab:orange", linestyle=":", alpha=0.8)
    ax.axvline(thresholds[idx_cl], color="tab:blue", linestyle=":", alpha=0.8)
    ax.set_xlabel("BDT cut threshold (zoom >= 0.80)")
    ax.set_ylabel("Normalized FOM")
    ax.set_title(f"FOM scan (zoom): {track}")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(f"bdt_plots/fom_{track}.png", dpi=150)
    plt.close(fig)


def train_for_track(track):
    print(f"\n==================== TRACK: {track} ====================")
    cfg = TRACK_CONFIGS[track]

    # sklejamy sygnal (1) i przefiltrowane tlo (0) osobno dla zbioru even i odd
    # ignore_index=True daje ciagla numeracje wierszy 0..N-1 bez duplikatow indeksow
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

    # jawnie wyrzucamy masy i target z listy cech wejsciowych X - to gwarancja, ze model nie widzi masy
    feature_cols = [c for c in df_even.columns if c not in ("B_M", "D_M", "target")]
    print(
        f"[{track}] (bkg B_M >= {BKG_BM_MIN:.0f} MeV) "
        f"even: sig={(df_even['target']==1).sum()}, bkg={(df_even['target']==0).sum()} | "
        f"odd: sig={(df_odd['target']==1).sum()}, bkg={(df_odd['target']==0).sum()}"
    )

    # najpierw sprawdzamy korelacje z masa na calosci (even + odd)
    print_mass_correlations(
        pd.concat([df_even, df_odd], ignore_index=True), feature_cols, track
    )

    # 2-fold cross-validation: pierwszy model uczy sie na even i ocenia odd, drugi odwrotnie
    folds = [
        (f"{track}_even_model", df_even, df_odd),
        (f"{track}_odd_model", df_odd, df_even),
    ]

    summary = []
    oof_parts = (
        []
    )  # tu zbierzemy predykcje out-of-fold z obu foldow (100% danych bez wycieku)

    for run_tag, df_tr, df_te in folds:
        # rozdzielamy macierz cech X i wektor etykiet y dla treningu i testu
        X_tr, y_tr = df_tr[feature_cols], df_tr["target"].values
        X_te, y_te = df_te[feature_cols], df_te["target"].values

        # waga klasy pozytywnej: w LL mamy ~30k sig i ~7k bkg (po cieciu 5480),
        # wiec scale_pos_weight = n_neg/n_pos wyrownuje wklad obu klas do funkcji straty (log-loss)
        n_pos = (y_tr == 1).sum()
        n_neg = (y_tr == 0).sum()
        spw = n_neg / n_pos

        model = XGBClassifier(
            n_estimators=400,  # maksymalna liczba drzew budowanych sekwencyjnie
            max_depth=3,  # plytkie drzewa (max 8 lisci) -> lapia korelacje 2-3 zmiennych, ale nie kuja szumu
            learning_rate=0.05,  # krok uczenia (eta): male kroki = wolniejsza, ale gladsza zbieznosc bez przeuczenia
            subsample=0.8,  # kazde drzewo dostaje losowe 80% zdarzen (stochastic boosting -> mniejsza wariancja)
            colsample_bytree=0.8,  # kazde drzewo losuje 80% cech -> wymusza dywersyfikacje, nie opiera sie na 1 zmiennej
            min_child_weight=20,  # minimalna suma hesjanow w lisciu -> blokuje tworzenie lisci dla garstki zdarzen
            reg_lambda=5.0,  # regularyzacja L2 na wagach lisci -> tlumi ekstremalne wartosci logitow
            scale_pos_weight=spw,  # balansowanie liczebnosci klas sig/bkg w funkcji straty
            eval_metric="logloss",  # binarna entropia krzyzowa monitorowana na eval_set
            early_stopping_rounds=30,  # stop, jesli logloss na eval_set nie poprawi sie przez 30 kolejnych drzew
            random_state=42,  # ustalone ziarno losowosci -> pelna powtarzalnosc wynikow miedzy uruchomieniami
            n_jobs=-1,  # uzywa wszystkich rdzeni CPU na Macu
        )

        # UWAGA metodologiczna: podanie X_te jako eval_set do early_stopping powoduje drobny przeciek informacji
        # o optymalnej liczbie drzew (nie wag lisci). Tu akurat logloss malal do konca (396-399 drzew),
        # wiec wplyw jest praktycznie zerowy, ale w pelni purystycznie wydziela sie osobny maly zbior walidacyjny z X_tr
        model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_te, y_te)],
            verbose=False,
        )

        # predict_proba zwraca 2 kolumny: [P(bkg), P(sig)] -> bierzemy kolumne [:, 1]
        p_tr = model.predict_proba(X_tr)[:, 1]
        p_te = model.predict_proba(X_te)[:, 1]
        # output_margin=True daje surowa sume wag drzew przed sigmoida (logit) do wykresu przeuczenia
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
        )

        # zapis wytrenowanego modelu w czytelnym, przenosnym formacie JSON (ladowany pozniej w apply_bdt.py)
        model.save_model(f"bdt_models/{run_tag}.json")
        summary.append((run_tag, model.best_iteration, auc_tr, auc_te, ks_sig, ks_bkg))

        # zapisujemy TYLKO predykcje na zbiorze testowym (df_te), zeby zlozyc bezstronny zbior OOF
        oof_df = df_te[["B_M", "D_M", "target"]].copy()
        oof_df["bdt_score"] = p_te
        oof_parts.append(oof_df)

    # laczymy oba foldy OOF (even ocenione przez odd + odd ocenione przez even) i robimy finalne testy
    df_oof = pd.concat(oof_parts, ignore_index=True)
    plot_mass_sculpting(df_oof, track)
    plot_fom_scan(df_oof, track)

    return summary


# blok uruchamiany TYLKO przy bezposrednim wywolaniu 'python3 train_bdt.py'
# dzieki temu import 'from train_bdt import load_and_engineer' w apply_bdt.py NIE odpala ponownego treningu
if __name__ == "__main__":
    all_summary = []
    for trk in ["DD", "LL"]:
        all_summary.extend(train_for_track(trk))

    # sformatowana tabela zbiorcza dla wszystkich 4 modeli (:<18 wyrownanie do lewej, :>8.4f do prawej z 4 miejscami)
    print("\n" + "=" * 86)
    print(
        f"{'MODEL':<18} | {'TREES':>5} | {'AUC_TR':>8} | {'AUC_TE':>8} | {'KS_SIG':>8} | {'KS_BKG':>8}"
    )
    print("-" * 86)
    for tag, best_it, auc_tr, auc_te, ks_s, ks_b in all_summary:
        print(
            f"{tag:<18} | {best_it:>5} | {auc_tr:>8.4f} | {auc_te:>8.4f} | {ks_s:>8.3f} | {ks_b:>8.3f}"
        )
    print("=" * 86 + "\n")
