import argparse
import os
import sys
import ROOT

# wyciszenie logow roofita i tryb wsadowy (bez wyskakujacych okienek)
ROOT.RooMsgService.instance().setGlobalKillBelow(ROOT.RooFit.WARNING)
ROOT.gROOT.SetBatch(True)

os.makedirs("fity/przejsciowy", exist_ok=True)

# biblioteka czastek (parametry fizyczne i okna masowe)
PARTICLES = {
    "KS0": {
        "mass_var": "KS0_M",
        "cat_var": "KS0_BKGCAT",
        "limits_DD": (420, 580),
        "limits_LL": (440, 560),
        "mean_init": (497.6, 490, 510),
        "sigma_init": (
            5.46,
            1.0,
            25.0,
        ),  # podniesiony sufit zeby nie walilo w 15 przy hypatia_tails
        "nbins": 100,
    },
    "D": {
        "mass_var": "D_M",
        "cat_var": "D_BKGCAT",
        "limits_DD": (1880, 2060),
        "limits_LL": (1880, 2060),
        "mean_init": (1968.3, 1940, 1990),
        "sigma_init": (7.5, 1.0, 25.0),  # start blizej waskiego rdzenia (~7 MeV z noty)
        "nbins": 100,
    },
    "B": {
        "mass_var": "B_M",
        "cat_var": "B_BKGCAT",
        "limits_DD": (5000, 5700),
        "limits_LL": (5000, 5700),
        "mean_init": (5366.9, 5300, 5420),
        "sigma_init": (
            13.0,
            1.0,
            55.0,
        ),  # start blizej waskiego rdzenia (~13 MeV z noty)
        "nbins": 100,
    },
    "Kstar": {
        "mass_var": "B_M_K0Pi",
        "cat_var": "B_BKGCAT",
        "limits_DD": (700, 1200),  # szersze okno na dlugie ogony rezonansu
        "limits_LL": (700, 1200),  # szersze okno na dlugie ogony rezonansu
        "mean_init": (892.0, 860, 920),
        "sigma_init": (45.0, 5.0, 90.0),
        "nbins": 100,
    },
}

# biblioteka modeli (architektura PDF i parametry ksztaltu)
MODELS = {
    "hypatia_core": {
        "family": "hypatia_johnson",
        "hypatia_role": "core",  # Hypatia = symetryczny rdzen, Johnson = asymetryczne ogony
        "asym_hypatia": False,  # wspolne a1=a2 (brak asymetrii w Hypatii)
        "label": "Hypatia (core) + Johnson (tails)",
        "prefix": "hyp_core",
        "lambda_init": -2.5,
        "a_init": (2.0, 0.5, 10.0),
        "n_init": (2.0, 0.5, 15.0),
        "nu_init": (0.0, -5.0, 5.0),  # wolne nu -> cala asymetria w Johnsonie
        "tau_init": (1.5, 0.1, 10.0),
        "frac_init": (0.60, 0.05, 0.95),  # szerszy zakres zeby nie walilo w dolny limit
        "tail_scale": 1.8,
    },
    "hypatia_tails": {
        "family": "hypatia_johnson",
        "hypatia_role": "tails",  # Johnson = waski rdzen, Hypatia = asymetryczne ogony (jak w nocie LHCb)
        "asym_hypatia": True,  # niezalezne a1 i a2 -> lewy ogon radiacyjny z bkgcat 50
        "label": "Johnson (core) + Hypatia (tails)",
        "prefix": "hyp_tails",
        "lambda_init": -1.5,
        "a_init": (2.0, 0.5, 10.0),
        "n_init": (2.0, 0.5, 15.0),
        "nu_init": (0.0, -5.0, 5.0),
        "tau_init": (1.5, 0.1, 10.0),
        "frac_init": (0.20, 0.02, 0.70),  # ulamek Hypatii (ogony)
        "tail_scale": 2.2,
    },
    "crystal_ball": {
        "family": "crystal_ball",
        "label": "Double-Sided Crystal Ball",
        "prefix": "dscb",
        "alpha_l_init": (1.5, 0.2, 10.0),
        "n_l_init": (3.0, 0.5, 20.0),
        "alpha_r_init": (1.5, 0.2, 10.0),
        "n_r_init": (3.0, 0.5, 20.0),
    },
    "breit_wigner": {
        "family": "breit_wigner",
        "label": "Breit-Wigner",
        "prefix": "bw",
    },
    "double_gauss": {
        "family": "double_gauss",
        "label": "Double Gaussian",
        "prefix": "dgauss",
        "frac_init": (0.70, 0.10, 0.95),  # ulamek waskiego Gaussa (rdzenia)
        "tail_scale": 2.5,  # mnoznik startowy drugiego Gaussa (ogonow)
    },
}

# konfiguracja zestawow plikow dla 'new' (even/odd) i 'old' (magup/magdown)
DATASETS = {
    "new": [
        {
            "id": "DD_even",
            "file": "sig_all_vars_DD_even.root",
            "tree": "DecayTree",
            "track": "DD",
            "subtag": "even",
        },
        {
            "id": "DD_odd",
            "file": "sig_all_vars_DD_odd.root",
            "tree": "DecayTree",
            "track": "DD",
            "subtag": "odd",
        },
        {
            "id": "LL_even",
            "file": "sig_all_vars_LL_even.root",
            "tree": "DecayTree",
            "track": "LL",
            "subtag": "even",
        },
        {
            "id": "LL_odd",
            "file": "sig_all_vars_LL_odd.root",
            "tree": "DecayTree",
            "track": "LL",
            "subtag": "odd",
        },
    ],
    "old": [
        {
            "id": "DD_magup",
            "file": "Bs_DsKstar_magup.root",
            "tree": "DD_KKpi/DecayTree",
            "track": "DD",
            "subtag": "magup",
        },
        {
            "id": "LL_magup",
            "file": "Bs_DsKstar_magup.root",
            "tree": "LL_KKpi/DecayTree",
            "track": "LL",
            "subtag": "magup",
        },
        {
            "id": "DD_magdown",
            "file": "Bs_DsKstar_magdown.root",
            "tree": "DD_KKpi/DecayTree",
            "track": "DD",
            "subtag": "magdown",
        },
        {
            "id": "LL_magdown",
            "file": "Bs_DsKstar_magdown.root",
            "tree": "LL_KKpi/DecayTree",
            "track": "LL",
            "subtag": "magdown",
        },
    ],
}

# nadpisania specyficzne dla konkretnej pary (czastka, model)
# odpalaja sie tylko wtedy gdy oba klucze pasuja, dla innych modeli sa ignorowane
FIT_OVERRIDES = {
    ("D", "hypatia_tails"): {
        "fixed": {"lambda_h": -1.1, "n_h": 2.0, "nu_j": 0.0, "frac": 0.15},
    },
    ("B", "hypatia_tails"): {
        "fixed": {"n_h": 2.0},
        "ranges": {"frac": (0.20, 0.02, 0.70)},
    },
    ("D", "hypatia_core"): {
        "fixed": {"n_h": 2.0},
    },
    ("B", "hypatia_core"): {
        "fixed": {"n_h": 2.0},
    },
}


def build_signal_model(mass_roo, part_cfg, model_cfg, suffix=""):
    family = model_cfg["family"]
    mean_val, mean_min, mean_max = part_cfg["mean_init"]
    sig_val, sig_min, sig_max = part_cfg["sigma_init"]

    mean = ROOT.RooRealVar(f"mean{suffix}", "mean", mean_val, mean_min, mean_max)

    # Breit-Wigner
    if family == "breit_wigner":
        width = ROOT.RooRealVar(
            f"width{suffix}", "BW width", sig_val, sig_min, sig_max * 2.0
        )
        pdf = ROOT.RooBreitWigner(
            f"bw{suffix}", "Breit-Wigner PDF", mass_roo, mean, width
        )
        return {
            "pdf": pdf,
            "mean": mean,
            "sigma_main": width,
            "sigma_label": "#Gamma",
            "params": {"mean": mean, "width": width},
            "keep_alive": [pdf, width],
        }

    # double-Sided Crystal Ball
    if family == "crystal_ball":
        sigma = ROOT.RooRealVar(f"sigma{suffix}", "sigma CB", sig_val, sig_min, sig_max)
        al_val, al_min, al_max = model_cfg["alpha_l_init"]
        nl_val, nl_min, nl_max = model_cfg["n_l_init"]
        ar_val, ar_min, ar_max = model_cfg["alpha_r_init"]
        nr_val, nr_min, nr_max = model_cfg["n_r_init"]

        alpha_l = ROOT.RooRealVar(f"alpha_l{suffix}", "alphaL", al_val, al_min, al_max)
        n_l = ROOT.RooRealVar(f"n_l{suffix}", "nL", nl_val, nl_min, nl_max)
        alpha_r = ROOT.RooRealVar(f"alpha_r{suffix}", "alphaR", ar_val, ar_min, ar_max)
        n_r = ROOT.RooRealVar(f"n_r{suffix}", "nR", nr_val, nr_min, nr_max)

        pdf = ROOT.RooCrystalBall(
            f"dscb{suffix}",
            "Double-Sided Crystal Ball",
            mass_roo,
            mean,
            sigma,
            alpha_l,
            n_l,
            alpha_r,
            n_r,
        )
        return {
            "pdf": pdf,
            "mean": mean,
            "sigma_main": sigma,
            "sigma_label": "#sigma_{CB}",
            "params": {
                "mean": mean,
                "sigma": sigma,
                "alpha_l": alpha_l,
                "n_l": n_l,
                "alpha_r": alpha_r,
                "n_r": n_r,
            },
            "keep_alive": [pdf, sigma, alpha_l, n_l, alpha_r, n_r],
        }

    # double Gaussian
    if family == "double_gauss":
        t_scale = model_cfg["tail_scale"]
        f_val, f_min, f_max = model_cfg["frac_init"]

        sigma1 = ROOT.RooRealVar(
            f"sigma1{suffix}", "core sigma", sig_val, sig_min, sig_max
        )
        sigma2 = ROOT.RooRealVar(
            f"sigma2{suffix}",
            "tail sigma",
            sig_val * t_scale,
            sig_val,
            sig_max * 3.0,
        )
        gauss1 = ROOT.RooGaussian(
            f"gauss1{suffix}", "Core Gauss", mass_roo, mean, sigma1
        )
        gauss2 = ROOT.RooGaussian(
            f"gauss2{suffix}", "Tail Gauss", mass_roo, mean, sigma2
        )
        frac = ROOT.RooRealVar(f"frac{suffix}", "core fraction", f_val, f_min, f_max)

        pdf = ROOT.RooAddPdf(
            f"dgauss{suffix}",
            "Double Gaussian",
            ROOT.RooArgList(gauss1, gauss2),
            ROOT.RooArgList(frac),
        )
        return {
            "pdf": pdf,
            "mean": mean,
            "sigma_main": sigma1,
            "sigma_label": "#sigma_{core}",
            "params": {
                "mean": mean,
                "sigma1": sigma1,
                "sigma2": sigma2,
                "frac": frac,
            },
            "keep_alive": [pdf, sigma1, sigma2, gauss1, gauss2, frac],
        }

        # hypatia + Johnson SU
    t_scale = model_cfg["tail_scale"]
    if model_cfg["hypatia_role"] == "core":
        sigma_h = ROOT.RooRealVar(
            f"sigma_h{suffix}", "sigma Hypatia (core)", sig_val, sig_min, sig_max
        )
        sigma_j = ROOT.RooRealVar(
            f"sigma_j{suffix}",
            "sigma Johnson (tails)",
            sig_val * t_scale,
            sig_min,  # brak twardej sciany na sig_val -> hesjan sie nie wywala
            sig_max * 2.5,
        )
        sigma_main = sigma_h
        sigma_label = "#sigma_{H,core}"
    else:
        sigma_j = ROOT.RooRealVar(
            f"sigma_j{suffix}", "sigma Johnson (core)", sig_val, sig_min, sig_max
        )
        sigma_h = ROOT.RooRealVar(
            f"sigma_h{suffix}",
            "sigma Hypatia (tails)",
            sig_val * t_scale,
            sig_min,  # brak twardej sciany na sig_val
            sig_max * 2.5,
        )
        sigma_main = sigma_j
        sigma_label = "#sigma_{J,core}"

    lambda_h = ROOT.RooRealVar(
        f"lambda_h{suffix}", "lambda", model_cfg["lambda_init"], -10.0, -0.5
    )
    lambda_h.setConstant(True)
    # jawny zakres przed zamrozeniem zeby roofit nie sypal warningami o [-inf, inf]
    zeta_h = ROOT.RooRealVar(f"zeta_h{suffix}", "zeta", 0.0, 0.0, 1.0)
    zeta_h.setConstant(True)
    beta_h = ROOT.RooRealVar(f"beta_h{suffix}", "beta", 0.0, -1.0, 1.0)
    beta_h.setConstant(True)

    a_val, a_min, a_max = model_cfg["a_init"]
    n_val, n_min, n_max = model_cfg["n_init"]
    n_h = ROOT.RooRealVar(f"n_h{suffix}", "n_sym", n_val, n_min, n_max)

    if model_cfg.get("asym_hypatia", False):
        # niezalezne a1 i a2 na lewy ogon radiacyjny (bkgcat 50)
        a1_h = ROOT.RooRealVar(f"a1_h{suffix}", "a1", a_val, a_min, a_max)
        a2_h = ROOT.RooRealVar(f"a2_h{suffix}", "a2", a_val, a_min, a_max)
        tail_params = {"a1_h": a1_h, "a2_h": a2_h}
        tail_keep = [a1_h, a2_h]
    else:
        # wspolne a_h dla obu stron -> symetryczna hypatia
        a1_h = ROOT.RooRealVar(f"a_h{suffix}", "a_sym", a_val, a_min, a_max)
        a2_h = a1_h
        tail_params = {"a_h": a1_h}
        tail_keep = [a1_h]

    hypatia = ROOT.RooHypatia2(
        f"hypatia{suffix}",
        "Hypatia PDF",
        mass_roo,
        lambda_h,
        zeta_h,
        beta_h,
        sigma_h,
        mean,
        a1_h,
        n_h,
        a2_h,
        n_h,
    )

    nu_val, nu_min, nu_max = model_cfg["nu_init"]
    tau_val, tau_min, tau_max = model_cfg["tau_init"]
    nu_j = ROOT.RooRealVar(f"nu_j{suffix}", "nu", nu_val, nu_min, nu_max)
    tau_j = ROOT.RooRealVar(f"tau_j{suffix}", "tau", tau_val, tau_min, tau_max)

    johnson = ROOT.RooJohnson(
        f"johnson{suffix}", "Johnson SU PDF", mass_roo, mean, sigma_j, nu_j, tau_j
    )

    f_val, f_min, f_max = model_cfg["frac_init"]
    frac = ROOT.RooRealVar(f"frac{suffix}", "Hypatia fraction", f_val, f_min, f_max)

    pdf = ROOT.RooAddPdf(
        f"signal_model{suffix}",
        model_cfg["label"],
        ROOT.RooArgList(hypatia, johnson),
        ROOT.RooArgList(frac),
    )

    params_dict = {
        "mean": mean,
        "sigma_h": sigma_h,
        "sigma_j": sigma_j,
        "lambda_h": lambda_h,
        "zeta_h": zeta_h,
        "beta_h": beta_h,
        "n_h": n_h,
        "nu_j": nu_j,
        "tau_j": tau_j,
        "frac": frac,
    }
    params_dict.update(tail_params)

    return {
        "pdf": pdf,
        "mean": mean,
        "sigma_main": sigma_main,
        "sigma_label": sigma_label,
        "params": params_dict,
        "keep_alive": [
            pdf,
            hypatia,
            johnson,
            frac,
            sigma_h,
            sigma_j,
            lambda_h,
            zeta_h,
            beta_h,
            n_h,
            nu_j,
            tau_j,
        ]
        + tail_keep,
    }


def run_fit(mc_type, file_cfg, part_name, part_cfg, model_name, model_cfg):
    file_name = file_cfg["file"]
    tree_path = file_cfg["tree"]
    track = file_cfg["track"]
    subtag = file_cfg["subtag"]

    mass_var = part_cfg["mass_var"]
    cat_var = part_cfg["cat_var"]
    nbins = part_cfg["nbins"]
    low_limit, upp_limit = part_cfg[f"limits_{track}"]

    prefix = model_cfg["prefix"]
    run_id = f"{mc_type}_{part_name}_{prefix}_{subtag}_{track}"
    print(
        f"\n---> fitting: {run_id} (model: {model_name}, file: {file_name}, var: {mass_var}) <---"
    )

    file = ROOT.TFile.Open(file_name, "READ")
    if not file or file.IsZombie():
        print(f"error: cant open file {file_name}!")
        return None

    tree = file.Get(tree_path)
    if not tree:
        alt_tree_path = f"{track}_KKpi/DecayTree"
        tree = file.Get(alt_tree_path)
        if not tree:
            print(
                f"error: tree not found ('{tree_path}' or '{alt_tree_path}') in {file_name}!"
            )
            file.Close()
            return None

    mass_roo = ROOT.RooRealVar(
        mass_var, f"{part_name} mass [MeV/c2]", low_limit, upp_limit
    )
    bkgcat_roo = ROOT.RooRealVar(cat_var, "background category", 0, 150)

    # ciecie zakresu masy i bkgcat od razu przy imporcie -> brak warningow o out-of-range events
    cut_expr = (
        f"{mass_var} >= {low_limit} && {mass_var} <= {upp_limit} "
        f"&& ({cat_var} < 30)"
    )
    reduced_data = ROOT.RooDataSet(
        f"data_{run_id}",
        "data",
        ROOT.RooArgSet(mass_roo, bkgcat_roo),
        ROOT.RooFit.Import(tree),
        ROOT.RooFit.Cut(cut_expr),
    )

    model_bundle = build_signal_model(
        mass_roo, part_cfg, model_cfg, suffix=f"_{run_id}"
    )
    signal_model = model_bundle["pdf"]
    mean = model_bundle["mean"]
    sigma_main = model_bundle["sigma_main"]
    sigma_label = model_bundle["sigma_label"]

    # nakladanie zamrozen i zakresow z FIT_OVERRIDES dla danej pary (czastka, model)
    override = FIT_OVERRIDES.get((part_name, model_name), {})
    params = model_bundle["params"]

    for par_name, val in override.get("fixed", {}).items():
        if par_name in params:
            p = params[par_name]
            if p.hasMin() and val < p.getMin():
                p.setMin(val)
            if p.hasMax() and val > p.getMax():
                p.setMax(val)
            p.setVal(val)
            p.setConstant(True)

    for par_name, (val, low, high) in override.get("ranges", {}).items():
        if par_name in params:
            p = params[par_name]
            p.setRange(low, high)
            p.setVal(val)
            p.setConstant(False)

    # wstepne dopasowanie bez liczenia hesjanu (wyjscie z lokalnych minimow)
    signal_model.fitTo(
        reduced_data,
        ROOT.RooFit.PrintLevel(-1),
        ROOT.RooFit.Offset(True),
        ROOT.RooFit.Hesse(False),
    )

    # wlasciwe dopasowanie ze stabilnego punktu startowego + pelny hesjan
    fit_result = signal_model.fitTo(
        reduced_data,
        ROOT.RooFit.PrintLevel(-1),
        ROOT.RooFit.Offset(True),
        ROOT.RooFit.Save(),
    )

    # diagnostyka zbieznosci i wykrywanie parametrow dobijajacych do granic
    n_events = reduced_data.numEntries()
    fit_status = fit_result.status()
    cov_qual = fit_result.covQual()

    at_limit = []
    float_pars = fit_result.floatParsFinal()
    for i in range(float_pars.getSize()):
        p = float_pars.at(i)
        if p.hasMin() and p.hasMax():
            span = p.getMax() - p.getMin()
            if span > 0 and (
                abs(p.getVal() - p.getMin()) < 1e-3 * span
                or abs(p.getVal() - p.getMax()) < 1e-3 * span
            ):
                clean_name = p.GetName().replace(f"_{run_id}", "")
                at_limit.append(clean_name)

    frame = mass_roo.frame(
        ROOT.RooFit.Title(
            f"{model_cfg['label']}: {part_name} ({mc_type} | {track} {subtag})"
        )
    )

    reduced_data.plotOn(frame, ROOT.RooFit.Binning(nbins))
    signal_model.plotOn(
        frame, ROOT.RooFit.LineColor(ROOT.kRed), ROOT.RooFit.Precision(1e-5)
    )

    nparams = float_pars.getSize()
    chi2_ndf = frame.chiSquare(nparams)

    pull_graph = frame.pullHist()
    pull_hist = ROOT.TH1F(
        f"pull_hist_{run_id}", ";mass [MeV/c^{2}];pull", nbins, low_limit, upp_limit
    )
    x_vals = pull_graph.GetX()
    y_vals = pull_graph.GetY()
    for i in range(pull_graph.GetN()):
        bin_idx = pull_hist.FindBin(x_vals[i])
        pull_hist.SetBinContent(bin_idx, y_vals[i])

    pull_hist.SetFillColor(ROOT.kAzure - 9)
    pull_hist.SetLineColor(ROOT.kBlue + 2)
    pull_hist.SetStats(0)
    pull_hist.GetYaxis().SetRangeUser(-5, 5)
    pull_hist.GetYaxis().SetTitleSize(0.08)
    pull_hist.GetYaxis().SetTitleOffset(0.5)

    canvas = ROOT.TCanvas(f"canvas_{run_id}", "fit and pull", 800, 800)

    pad1 = ROOT.TPad(f"pad1_{run_id}", "pad1", 0, 0.3, 1, 1.0)
    pad1.SetBottomMargin(0.12)
    pad1.Draw()

    pad2 = ROOT.TPad(f"pad2_{run_id}", "pad2", 0, 0.05, 1, 0.3)
    pad2.SetTopMargin(0.05)
    pad2.SetBottomMargin(0.3)
    pad2.Draw()

    pad1.cd()
    frame.Draw()

    latex = ROOT.TLatex()
    latex.SetNDC()
    latex.SetTextSize(0.04)
    latex.DrawLatex(0.15, 0.85, f"#chi^{{2}}/ndf = {chi2_ndf:.2f}")
    latex.DrawLatex(0.15, 0.79, f"#mu = {mean.getVal():.2f} #pm {mean.getError():.2f}")
    latex.DrawLatex(
        0.15,
        0.73,
        f"{sigma_label} = {sigma_main.getVal():.2f} #pm {sigma_main.getError():.2f}",
    )

    pad2.cd()
    pull_hist.Draw("HIST")

    line = ROOT.TLine(low_limit, 0, upp_limit, 0)
    line.SetLineColor(ROOT.kBlack)
    line.SetLineStyle(2)
    line.Draw("SAME")

    out_name = f"30_{prefix}_{part_name}_{subtag}_{track}.png"
    canvas.SaveAs(f"fity/przejsciowy/{out_name}")
    file.Close()

    return {
        "run_id": run_id,
        "n_events": n_events,
        "chi2_ndf": chi2_ndf,
        "mean": (mean.getVal(), mean.getError()),
        "sigma": (sigma_main.getVal(), sigma_main.getError()),
        "status": fit_status,
        "cov_qual": cov_qual,
        "at_limit": at_limit,
    }


# wlasny parser z czytelnym komunikatem pomocy i bledow w terminalu
class CustomParser(argparse.ArgumentParser):
    def format_help(self):
        return (
            "\n"
            "usage: python3 hypatia.py <particles> <models> [-m MC] [-s SAMPLE]\n"
            "\n"
            "required (any order, space-separated or 'all'):\n"
            f"  particles : {', '.join(PARTICLES.keys())}, all\n"
            f"  models    : {', '.join(MODELS.keys())}, all\n"
            "\n"
            "optional flags:\n"
            "  -f / --model  : alternative model selection (eg. -f crystal_ball)\n"
            "  -m / --mc     : MC set -> new, old, all (default: new)\n"
            "  -s / --sample : sample -> all, DD, LL, even, odd, magup, magdown,\n"
            "                  DD_even, DD_odd, LL_even, LL_odd, DD_magup, LL_magup,\n"
            "                  DD_magdown, LL_magdown (default: all)\n"
            "\n"
            "examples:\n"
            "  python3 hypatia.py B hypatia_tails\n"
            "  python3 hypatia.py KS0 D crystal_ball double_gauss -m old -s LL\n"
            "  python3 hypatia.py all breit_wigner -s DD_even\n"
            "\n"
        )

    def error(self, message):
        if "required: targets" in message:
            message = "missing required arguments (provide particle and model)"
        sys.stderr.write(f"\nerror: {message}\n")
        sys.stderr.write(self.format_help())
        sys.exit(2)


if __name__ == "__main__":
    part_choices = list(PARTICLES.keys())
    model_choices = list(MODELS.keys())
    all_valid_tokens = part_choices + model_choices + ["all"]

    parser = CustomParser(
        description=(
            "a script for mass distribution fitting. at least one particle name AND"
            "at least one model needed as input in terminal."
        )
    )
    parser.add_argument(
        "targets",
        nargs="+",
        choices=all_valid_tokens,
        help=(
            f"particles ({', '.join(part_choices)}, all) and models "
            f"({', '.join(model_choices)}, all)."
        ),
    )
    parser.add_argument(
        "-f",
        "--model",
        nargs="+",
        choices=model_choices + ["all"],
        help="optional flag for model choice (you can insert the model after the particle name).",
    )
    parser.add_argument(
        "-m",
        "--mc",
        choices=["new", "old", "all"],
        default="new",
        help="MC set (default: new)",
    )
    parser.add_argument(
        "-s",
        "--sample",
        default="all",
        help="exact sample eg. DD_even, LL, odd (defalut: all -> DD+LL and even+odd)",
    )

    args = parser.parse_args()

    # Rozdzielenie wpisanych argumentow na liste czastek i liste modeli
    part_list = [t for t in args.targets if t in PARTICLES]
    model_list = [t for t in args.targets if t in MODELS]

    if args.model:
        if "all" in args.model:
            model_list = list(MODELS.keys())
        else:
            model_list.extend(args.model)

    # Obsluga slowa kluczowego 'all'
    all_count = args.targets.count("all")
    if all_count >= 2:
        part_list = list(PARTICLES.keys())
        model_list = list(MODELS.keys())
    elif all_count == 1:
        if not part_list:
            part_list = list(PARTICLES.keys())
        elif not model_list:
            model_list = list(MODELS.keys())

    # Usuniecie duplikatow przy zachowaniu kolejnosci
    part_list = list(dict.fromkeys(part_list))
    model_list = list(dict.fromkeys(model_list))

    if not part_list:
        parser.error(
            f"particle name needed! available: {', '.join(part_choices)} or 'all'."
        )
    if not model_list:
        parser.error(
            f"you need to pick a model! available: {', '.join(model_choices)} or 'all'."
        )

    mc_list = ["new", "old"] if args.mc == "all" else [args.mc]
    summary_results = []

    for mc_key in mc_list:
        files_to_run = DATASETS[mc_key]

        if args.sample != "all":
            files_to_run = [
                f
                for f in files_to_run
                if args.sample in (f["id"], f["track"], f["subtag"])
            ]
            if not files_to_run:
                print(f"no sample '{args.sample}' in '{mc_key}' set.")
                continue

        for part_name in part_list:
            part_cfg = PARTICLES[part_name]
            for model_name in model_list:
                model_cfg = MODELS[model_name]
                for file_cfg in files_to_run:
                    res = run_fit(
                        mc_key, file_cfg, part_name, part_cfg, model_name, model_cfg
                    )
                    if res:
                        summary_results.append(res)

    if summary_results:
        print("\n" + "=" * 108)
        print(
            f"{'RUN ID':<30} | {'N_EV':>6} | {'CHI2/NDF':>8} | "
            f"{'MEAN [MeV]':<15} | {'SIGMA/W [MeV]':<14} | {'ST/COV':^6} | {'LIMITS'}"
        )
        print("-" * 108)
        for r in summary_results:
            m_val, m_err = r["mean"]
            s_val, s_err = r["sigma"]
            st_cov = f"{r['status']}/{r['cov_qual']}"
            lim_str = ", ".join(r["at_limit"]) if r["at_limit"] else "OK"
            print(
                f"{r['run_id']:<30} | {r['n_events']:>6} | {r['chi2_ndf']:>8.2f} | "
                f"{m_val:>7.2f}+/-{m_err:<5.2f} | {s_val:>6.2f}+/-{s_err:<5.2f} | "
                f"{st_cov:^6} | {lim_str}"
            )
        print("=" * 108 + "\n")
