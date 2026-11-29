#!/usr/bin/env python3
"""
Somatic clock simulation for the Simons aspen proposal (Tahoe design, WGS).

Question: within one aspen stem, do somatic mutations follow CELLS MADE
(division clock) or YEARS / heat (time-damage clock)? And do mutations
from the growing tip reach the pollen?

Design simulated (per ramet, male clones):
  - 3 heights on the stem: base, middle, crown (next to a live flowering branch)
  - 2 sides at each height (south = A, north = B)  -> 6 cambium WGS libraries
  - 1 pooled pollen sample from the live branch    -> 1 WGS library
Each cambium sample gives: mutations found (M), cells made since that
piece of stem formed (D, from ring cell counts), and a heat-weighted
year count (Y, from temperature).

Core model for one cambium sample:
      expected M  =  u_d * D            (division clock)
                   +  u_t * Y            (time / damage clock)
                   +  false positives
Every number marked GUESS should be checked or replaced with data.

Run:  python3 somatic_clock_sim.py            (full run, ~minutes, 8 cores)
      python3 somatic_clock_sim.py --quick    (fast smoke test)
"""
import argparse, json, os, time
import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --------------------------------------------------------------------------
# PARAMETERS
# --------------------------------------------------------------------------
P = dict(
    genome_mb=442,            # JGI P. tremuloides CAM1604-4 HAP1 v3.0
    callable_frac=0.68,       # GUESS: ~300 Mb of 442 callable with short reads
    u_year=5e-10,             # per site per year; middle of 1e-10..1e-9 (trees)
    sampling_year=2028,
    age_min=60, age_max=110,  # GUESS: ramet (stem) ages, aspen stems ~80-120 yr
    h_max=22.0, h_tau=30.0,   # GUESS: height growth H(t)=h_max*(1-exp(-t/tau)), m
    h_base=0.5,               # m
    h_mid_frac=0.5,           # middle sample at 50% of current height
    h_crown_frac=0.75,        # crown sample next to the live branch (GUESS)
    cells_per_year=100,       # GUESS: ~2 mm ring / ~20 um radial cell size
    ring_noise_sd=0.25,       # year-to-year noise in cells made (log scale)
    side_sd=0.30,             # GUESS: log difference in growth between sides
                              #   (taper, light, lean, reaction wood)
    ramet_rate_sd=0.30,       # ramet-to-ramet variation in mutation rate (log)
    count_meas_sd=0.10,       # measurement error in cell counts
    # temperature (growing season, one site, Tahoe ~2000 m)
    t_mean=13.0,              # GUESS: May-Sep mean, deg C, early 1900s
    t_trend=0.015,            # deg C per year warming
    t_year_sd=0.8,            # year-to-year sd
    t_south=1.5,              # GUESS: south-side cambium warmer than north
    t_opt=16.0,               # GUESS: temperature of peak cambial growth (UNKNOWN)
    t_width=4.0,              # GUESS: width of the growth hump
    q10=2.0,                  # damage rises 2x per 10 deg C (chemistry default)
    # sequencing + calling
    depth=80,                 # WGS mean depth per library
    min_alt=5,                # alt reads needed to call
    p_clonal=0.5,             # GUESS: share of mutations filling the whole sample
    f_min=0.10,               # others fill 10-100% of the sampled cells
    fp_per_sample=1.0,        # GUESS: false calls per library after filtering
    sample_sd=0.20,           # GUESS: extra library-to-library noise in counts
                              #   (coverage, mosaic patch size, calling); log scale
    # ploidy
    triploid_cell_factor=0.8, # GUESS: bigger cells -> 20% fewer cells per ring
    # growing tip -> pollen
    apex_factor=0.5,          # GUESS: tip mutates at half the cambial yearly rate
    p_share=0.5,              # GUESS: share of tip mutations in BOTH the layer
                              #   that makes cambium and the layer that makes pollen
    gb_per_lane=1000,         # NovaSeq X 25B, per lane, 2x150 (CHECK with QB3)
)
G = P["genome_mb"] * 1e6 * P["callable_frac"]

# --------------------------------------------------------------------------
# BUILDING BLOCKS
# --------------------------------------------------------------------------
def hump(T):
    """Relative cells made per year at temperature T (1 at the optimum)."""
    return np.exp(-(T - P["t_opt"]) ** 2 / (2 * P["t_width"] ** 2))

def damage(T):
    """Relative DNA damage per year at temperature T (1 at t_mean)."""
    return np.exp(np.log(P["q10"]) / 10 * (T - P["t_mean"]))

def height(t):
    return P["h_max"] * (1 - np.exp(-t / P["h_tau"]))

def time_at_height(h):
    return -P["h_tau"] * np.log(1 - h / P["h_max"])

def sensitivity(ploidy, rng, n=200_000):
    """Share of real mutations we would call in one library."""
    clonal = rng.random(n) < P["p_clonal"]
    f = np.where(clonal, 1.0, rng.uniform(P["f_min"], 1.0, n))
    dp = rng.poisson(P["depth"], n)
    alt = rng.binomial(dp, f / ploidy)
    return float(np.mean(alt >= P["min_alt"]))

def temperature_series(rng, n_years=P["age_max"] + 1):
    """One site: growing-season temperature for each year back from sampling."""
    yrs = np.arange(P["sampling_year"] - n_years, P["sampling_year"])
    T = P["t_mean"] + P["t_trend"] * (yrs - yrs[0]) + rng.normal(0, P["t_year_sd"], n_years)
    return yrs, T

def simulate_ramet(rng, yrs, T, ploidy):
    """Return D (cells made), Y (heat-weighted years), years, for 6 samples."""
    age = rng.integers(P["age_min"], P["age_max"] + 1)
    birth = P["sampling_year"] - age
    H = height(age)
    heights = [P["h_base"], P["h_mid_frac"] * H, P["h_crown_frac"] * H]
    cell_f = 1.0 if ploidy == 2 else P["triploid_cell_factor"]
    D, Y, YRS = [], [], []
    for h in heights:
        t_form = time_at_height(h)                     # stem age when formed
        y0 = birth + int(np.ceil(t_form))
        sel = yrs >= y0
        Ty = T[sel]
        k = np.arange(sel.sum())                       # cambial age at this height
        age_trend = 0.6 + 0.8 * np.exp(-k / 40)
        side_logdiff = rng.normal(0, P["side_sd"])
        for side, dT in (("A", P["t_south"]), ("B", 0.0)):
            g = np.exp(+side_logdiff / 2 if side == "A" else -side_logdiff / 2)
            cells = (P["cells_per_year"] * cell_f * g * age_trend
                     * hump(Ty + dT) / hump(P["t_mean"])
                     * rng.lognormal(0, P["ring_noise_sd"], len(Ty)))
            D.append(cells.sum())
            Y.append(damage(Ty + dT).sum())
            YRS.append(len(Ty))
    return np.array(D), np.array(Y), np.array(YRS), age, H

def calibrate_u_d(seed=1):
    """Pick u_d so both clocks give the same mean count at the stem base."""
    rng = np.random.default_rng(seed)
    Ds, Ys = [], []
    for _ in range(40):
        yrs, T = temperature_series(rng)
        for _ in range(25):
            D, Y, *_ = simulate_ramet(rng, yrs, T, 2)
            Ds += list(D[:2]); Ys += list(Y[:2])
    return P["u_year"] * np.mean(Ys) / np.mean(Ds)

# --------------------------------------------------------------------------
# ONE SIMULATED STUDY + FIT
# --------------------------------------------------------------------------
def simulate_study(rng, n_ramets, truth, ploidy, u_d, sens):
    yrs, T = temperature_series(rng)
    rows = []
    for r in range(n_ramets):
        D, Y, YRS, age, H = simulate_ramet(rng, yrs, T, ploidy)
        m = rng.lognormal(0, P["ramet_rate_sd"])
        div = u_d * D
        tim = P["u_year"] * Y
        rate = {"division": div, "time": tim, "mixed": 0.5 * div + 0.5 * tim}[truth]
        lam = m * sens * ploidy * G * rate * rng.lognormal(0, P["sample_sd"], 6)
        M = rng.poisson(lam) + rng.poisson(P["fp_per_sample"], 6)
        D_meas = D * rng.lognormal(0, P["count_meas_sd"], 6)
        rows.append((M, D_meas, Y, YRS, age))
    return rows

def fit(rows):
    """Within-ramet multinomial fit: p_i proportional to a*D_i + b*Y_i + c.
    Comparing samples only WITHIN a stem cancels genotype and ramet rate.
    Returns LRT p-values for 'division matters' (a>0) and 'heat/time matters' (b>0),
    and the share of mutations attributed to division."""
    M = np.array([r[0] for r in rows], float)
    D = np.array([r[1] for r in rows]); Y = np.array([r[2] for r in rows])
    D = D / D.mean(); Y = Y / Y.mean()

    def nll(theta, use_a, use_b):
        a = np.exp(theta[0]) if use_a else 0.0
        b = np.exp(theta[1]) if use_b else 0.0
        w = a * D + b * Y + 1.0
        p = w / w.sum(1, keepdims=True)
        return -(M * np.log(p)).sum()

    def best(use_a, use_b):
        out = None
        for s in ((0, 0), (2, -2), (-2, 2), (3, 3)):
            res = minimize(nll, np.array(s, float), args=(use_a, use_b),
                           method="L-BFGS-B", bounds=[(-8, 12), (-8, 12)])
            if out is None or res.fun < out.fun:
                out = res
        return out

    full, no_a, no_b = best(1, 1), best(0, 1), best(1, 0)
    # overdispersion: Pearson chi2 / df of the full model (quasi-likelihood)
    a, b = np.exp(full.x)
    w = a * D + b * Y + 1.0
    E = M.sum(1, keepdims=True) * w / w.sum(1, keepdims=True)
    df = M.size - M.shape[0] - 2
    phi = max(1.0, ((M - E) ** 2 / np.maximum(E, 1e-9)).sum() / df)
    lr_a = max(0.0, 2 * (no_a.fun - full.fun)) / phi
    lr_b = max(0.0, 2 * (no_b.fun - full.fun)) / phi
    share_div = a * D.mean() / (a * D.mean() + b * Y.mean())
    return 0.5 * chi2.sf(lr_a, 1), 0.5 * chi2.sf(lr_b, 1), share_div

def pollen_study(rng, n_ramets, ploidy, sens):
    """Tip mutations that arose between base and crown: are they in pollen?"""
    both = conly = 0
    for _ in range(n_ramets):
        age = rng.integers(P["age_min"], P["age_max"] + 1)
        t_crown = time_at_height(P["h_crown_frac"] * height(age))
        m = rng.lognormal(0, P["ramet_rate_sd"])
        n = rng.poisson(m * ploidy * G * P["u_year"] * P["apex_factor"] * t_crown)
        u = rng.random(n)
        in_c = u < P["p_share"] + (1 - P["p_share"]) / 2          # cambium layer
        in_p = (u < P["p_share"]) | (u >= P["p_share"] + (1 - P["p_share"]) / 2)
        det_c = in_c & (rng.random(n) < sens)
        det_p = in_p & (rng.random(n) < sens)
        both += np.sum(det_c & det_p); conly += np.sum(det_c & ~det_p)
    # estimate: of tip mutations seen in crown cambium, the share also in pollen
    # (truth = p_share / (p_share + (1-p_share)/2) with the layer model above)
    seen = both + conly
    return (both / seen / sens) if seen else np.nan, seen

# --------------------------------------------------------------------------
# DRIVER
# --------------------------------------------------------------------------
def task(args):
    seed, n, truth, ploidy, u_d, sens, reps = args
    rng = np.random.default_rng(seed)
    pa, pb, sh, pol, seen = [], [], [], [], []
    for _ in range(reps):
        rows = simulate_study(rng, n, truth, ploidy, u_d, sens)
        x = fit(rows); pa.append(x[0]); pb.append(x[1]); sh.append(x[2])
        q, s = pollen_study(rng, n, ploidy, sens); pol.append(q); seen.append(s)
    pa, pb = np.array(pa), np.array(pb)
    return dict(n=n, truth=truth, ploidy=ploidy,
                power_div=float(np.mean(pa < 0.05)), power_time=float(np.mean(pb < 0.05)),
                share_div_med=float(np.nanmedian(sh)),
                share_div_lo=float(np.nanpercentile(sh, 10)), share_div_hi=float(np.nanpercentile(sh, 90)),
                pollen_med=float(np.nanmedian(pol)), pollen_lo=float(np.nanpercentile(pol, 10)),
                pollen_hi=float(np.nanpercentile(pol, 90)), pollen_seen=float(np.mean(seen)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    rng = np.random.default_rng(7)
    sens = {2: sensitivity(2, rng), 3: sensitivity(3, rng)}
    u_d = calibrate_u_d()
    print(f"sensitivity diploid {sens[2]:.2f}, triploid {sens[3]:.2f}; u_d = {u_d:.3e} per site per cell")

    Ns = [4, 8] if a.quick else [4, 8, 12, 16, 24, 32]
    reps = 20 if a.quick else 300
    jobs, seed = [], 100
    for ploidy in (2, 3):
        for truth in ("division", "time", "mixed"):
            for n in Ns:
                seed += 1; jobs.append((seed, n, truth, ploidy, u_d, sens[ploidy], reps))
    with Pool(min(8, os.cpu_count())) as pool:
        res = pool.map(task, jobs)
    json.dump(dict(params=P, sens=sens, u_d=u_d, results=res),
              open(os.path.join(a.out, "power_results.json"), "w"), indent=1)

    # ---------- example counts for one study of 16 diploid ramets ----------
    ex = {}
    for truth in ("division", "time"):
        rows = simulate_study(np.random.default_rng(11), 16, truth, 2, u_d, sens[2])
        ex[truth] = rows
    lib = {}
    for ploidy in (2, 3):
        rows = simulate_study(np.random.default_rng(12), 200, "mixed", ploidy, u_d, sens[ploidy])
        lib[ploidy] = float(np.mean([r[0][:2].mean() for r in rows]))

    make_figures(a.out, res, ex, Ns, sens, u_d, lib)
    write_summary(a.out, res, sens, u_d, lib, Ns)
    print(f"done in {time.time()-t0:.0f} s -> {a.out}")

def make_figures(out, res, ex, Ns, sens, u_d, lib):
    plt.rcParams.update({"font.size": 9, "font.family": "sans-serif"})
    # Fig 1 candidate: the theory curves
    T = np.linspace(5, 28, 300)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ax[0].plot(T, hump(T), color="#2a6f97", lw=2, label="cells made per year")
    ax[0].plot(T, damage(T) / damage(P["t_opt"]), color="#c0392b", lw=2, label="DNA damage per year")
    ax[0].axvspan(P["t_mean"] - 2, P["t_mean"] + 3.5, color="0.9", zorder=0)
    ax[0].text(P["t_mean"] + 0.7, 1.55, "Tahoe\nrange", ha="center", fontsize=7, color="0.4")
    ax[0].axvline(P["t_opt"], ls=":", color="0.5")
    ax[0].set(xlabel="Growing-season temperature (°C)", ylabel="Relative to optimum", title="(a) Inputs", ylim=(0, 1.9))
    ax[0].legend(frameon=False, fontsize=7, loc="upper left")
    div = hump(T) / hump(P["t_mean"]); tim = damage(T)
    for y, c, l in ((div, "#2a6f97", "division clock"), (tim, "#c0392b", "damage clock"),
                    (0.5 * div + 0.5 * tim, "#7d3c98", "both (50:50)")):
        ax[1].plot(T, y, color=c, lw=2, label=l)
    ax[1].axvline(P["t_opt"], ls=":", color="0.5")
    ax[1].set(xlabel="Growing-season temperature (°C)", ylabel="Mutations per year\n(relative to Tahoe mean)", title="(b) Predicted mutation rate")
    ax[1].legend(frameon=False, fontsize=7)
    for x in ax: x.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig1_model_curves.png"), dpi=300); plt.close(fig)

    # Power
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for i, ploidy in enumerate((2, 3)):
        for truth, c in (("division", "#2a6f97"), ("time", "#c0392b"), ("mixed", "#7d3c98")):
            r = sorted([x for x in res if x["ploidy"] == ploidy and x["truth"] == truth], key=lambda x: x["n"])
            ax[i].plot([x["n"] for x in r], [x["power_div"] for x in r], "o-", color=c, label=f"truth: {truth}")
        ax[i].axhline(0.8, ls=":", color="0.5"); ax[i].axhline(0.05, ls=":", color="0.7")
        ax[i].set(xlabel="Ramets sampled", title=f"{'Diploid' if ploidy==2 else 'Triploid'}: P(detect division effect)", ylim=(0, 1.02))
        ax[i].spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("Share of simulated studies\nwith p < 0.05"); ax[0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_power.png"), dpi=300); plt.close(fig)

    # Example: within-stem side differences
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    for i, truth in enumerate(("division", "time")):
        dx, dy = [], []
        for M, D, Y, YRS, age in ex[truth]:
            for k in (0, 2, 4):
                dx.append(np.log(D[k] / D[k + 1])); dy.append(M[k] - M[k + 1])
        ax[i].scatter(dx, dy, s=14, color="#2a6f97" if truth == "division" else "#c0392b", alpha=0.8)
        ax[i].axhline(0, color="0.8", lw=0.8); ax[i].axvline(0, color="0.8", lw=0.8)
        ax[i].set(xlabel="log(cells made, side A / side B)", title=f"Truth: {truth} clock (16 ramets)")
        ax[i].spines[["top", "right"]].set_visible(False)
    ax[0].set_ylabel("Mutations side A − side B")
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_example_sides.png"), dpi=300); plt.close(fig)

def write_summary(out, res, sens, u_d, lib, Ns):
    truth_tr = P["p_share"] / (P["p_share"] + (1 - P["p_share"]) / 2)
    L = ["# Simulation summary\n",
         f"- Callable genome {G/1e6:.0f} Mb; detection sensitivity at {P['depth']}x: diploid {sens[2]:.2f}, triploid {sens[3]:.2f}",
         f"- Calibrated u_d = {u_d:.2e} per site per cell made",
         f"- Mean mutations called per base-of-stem library (incl. FP): diploid {lib[2]:.1f}, triploid {lib[3]:.1f}\n",
         f"| ploidy | truth | ramets | P(detect division) | P(detect heat/time) | share by division (10-90%) | share of tip mutations also in pollen (truth {truth_tr:.2f}; 10-90%) | tip mutations seen |",
         "|---|---|---|---|---|---|---|---|"]
    for x in sorted(res, key=lambda x: (x["ploidy"], x["truth"], x["n"])):
        L.append(f"| {x['ploidy']}n | {x['truth']} | {x['n']} | {x['power_div']:.2f} | {x['power_time']:.2f} | "
                 f"{x['share_div_med']:.2f} ({x['share_div_lo']:.2f}-{x['share_div_hi']:.2f}) | "
                 f"{x['pollen_med']:.2f} ({x['pollen_lo']:.2f}-{x['pollen_hi']:.2f}) | {x['pollen_seen']:.1f} |")
    gb = P["genome_mb"] / 1000 * P["depth"] * 1.15
    L += ["", "## Sequencing per ramet (7 libraries: 6 cambium + 1 pollen)",
          f"- {gb:.0f} Gb per library at {P['depth']}x (+15% overhead); {P['gb_per_lane']/gb:.0f} libraries per lane"]
    for n in Ns:
        libs = 7 * n
        L.append(f"- {n} ramets: {libs} libraries, {libs*gb/1000:.1f} Tb, {libs*gb/P['gb_per_lane']:.1f} lanes")
    open(os.path.join(out, "SUMMARY.md"), "w").write("\n".join(L) + "\n")

if __name__ == "__main__":
    main()
