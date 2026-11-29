#!/usr/bin/env python3
"""Figure 1 for the proposal: (a) inputs, (b) predicted mutation rate,
(c) power vs ramets, (d) effect of cell-count error on false 'heat' detection,
(e) detection of mosaic aneuploidy (from mosaic_aneuploidy_sim.py).
Uses out/power_results.json from somatic_clock_sim.py and runs the panel-d sweep."""
import json, os
import numpy as np
from multiprocessing import Pool
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import somatic_clock_sim as S

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
SDS = [0.0, 0.05, 0.10, 0.20]
N, REPS = 24, 300
BLUE, RED, PURPLE = "#2a6f97", "#c0392b", "#7d3c98"

def sweep_one(args):
    sd, truth, seed = args
    S.P["count_meas_sd"] = sd
    rng = np.random.default_rng(seed)
    sens = S.sensitivity(2, rng)
    u_d = S.calibrate_u_d()
    r = S.task((seed, N, truth, 2, u_d, sens, REPS))
    return dict(sd=sd, truth=truth, power_time=r["power_time"], power_div=r["power_div"])

def main():
    res = json.load(open(os.path.join(OUT, "power_results.json")))["results"]
    jobs = [(sd, t, 500 + k) for k, (sd, t) in enumerate([(sd, t) for sd in SDS for t in ("division", "time")])]
    swf = os.path.join(OUT, "count_error_sweep.json")
    if os.path.exists(swf) and "--resweep" not in os.sys.argv:
        sw = json.load(open(swf))          # reuse the saved panel-d sweep
    else:
        with Pool(8) as p:
            sw = p.map(sweep_one, jobs)
        json.dump(sw, open(swf, "w"), indent=1)
    mos = json.load(open(os.path.join(OUT, "mosaic_aneuploidy_results.json")))["results"]

    plt.rcParams.update({"font.size": 8, "font.family": "sans-serif"})
    fig = plt.figure(figsize=(7.2, 5.0))
    gs = fig.add_gridspec(2, 6)
    a, b, c = fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]), fig.add_subplot(gs[0, 4:6])
    d, e = fig.add_subplot(gs[1, 0:3]), fig.add_subplot(gs[1, 3:6])
    T = np.linspace(5, 28, 300)
    # (a)
    a.plot(T, S.hump(T), color=BLUE, lw=2, label="cells made per year")
    a.plot(T, S.damage(T) / S.damage(S.P["t_opt"]), color=RED, lw=2, label="DNA damage per year")
    a.axvline(S.P["t_opt"], ls=":", color="0.5")
    a.text(S.P["t_opt"] + 0.4, 0.05, "growth\noptimum", fontsize=7, color="0.4")
    a.set(xlabel="Cambial temperature (°C)", ylabel="Relative to optimum", ylim=(0, 2.5))
    a.legend(frameon=False, fontsize=7, loc="upper left")
    # (b)
    div = S.hump(T) / S.hump(S.P["t_mean"]); tim = S.damage(T)
    for y, col, l in ((div, BLUE, "division clock"), (tim, RED, "damage clock"), (0.5 * div + 0.5 * tim, PURPLE, "both (50:50)")):
        b.plot(T, y, color=col, lw=2, label=l)
    b.axvline(S.P["t_opt"], ls=":", color="0.5")
    b.set(xlabel="Cambial temperature (°C)", ylabel="Mutations per year (relative)")
    b.legend(frameon=False, fontsize=7, loc="upper left")
    # (c) power with the corrected fit (counting error + free south-side damage term),
    #     under the stress scenario (south grows more, unmodelled UV, true Q10 2.5)
    rc = json.load(open(os.path.join(OUT, "robust_curve.json")))
    for truth, col in (("division", BLUE), ("mixed", PURPLE), ("time", RED)):
        rr = sorted([x for x in rc if x["truth"] == truth], key=lambda x: x["n"])
        c.plot([x["n"] for x in rr], [x["eiv_side_div"] for x in rr], "o-", color=col, ms=4, label=f"true clock: {truth}")
    c.axhline(0.8, ls=":", color="0.5"); c.axhline(0.05, ls=":", color="0.75")
    c.set(xlabel="Ramets sampled", ylabel="P(division effect detected)", ylim=(0, 1.03))
    c.legend(frameon=False, fontsize=7, loc="lower right", bbox_to_anchor=(1.0, 0.1))
    # (d) false 'heat' detection vs counting error: original fit vs corrected fit
    rob = json.load(open(os.path.join(OUT, "robustness_results.json")))["results"]
    sds = [0.0, 0.05, 0.10, 0.20]
    def fh(sd, key):
        r = [x for x in rob if x["scenario"] == "baseline" and x["truth"] == "division" and x["n"] == 24 and abs(x["count_sd"] - sd) < 1e-9]
        return r[0][key]
    xs = np.arange(len(sds)); wdt = 0.38
    d.bar(xs - wdt / 2, [fh(v, "naive_heat") for v in sds], wdt, color="0.7", label="counts treated as exact")
    d.bar(xs + wdt / 2, [fh(v, "eiv_side_heat") for v in sds], wdt, color=BLUE, label="counting error in model")
    d.set_xticks(xs); d.set_xticklabels([f"{int(v*100)}%" for v in sds])
    d.axhline(0.05, ls=":", color="0.5")
    d.set(xlabel="Error in cell counts (per sample)", ylabel="False 'heat' detection\n(true clock: division)", ylim=(0, 1.05))
    d.legend(frameon=False, fontsize=7, loc="upper left")
    # (e) mosaic aneuploidy detection (mosaic_aneuploidy_sim.py); gain and loss averaged
    fr = sorted({r["f"] for r in mos})
    def curve(noise, ploidy, key="power_any"):
        return [np.mean([r[key] for r in mos if r["noise"] == noise and r["ploidy"] == ploidy and r["f"] == f]) for f in fr]
    xs = [f * 100 for f in fr]
    for ploidy, col, lab in ((2, BLUE, "diploid"), (3, "#d35400", "triploid")):
        e.fill_between(xs, curve("high", ploidy), curve("low", ploidy), color=col, alpha=0.15, lw=0)
        e.plot(xs, curve("mid", ploidy), "o-", color=col, ms=4, label=lab)
        e.plot(xs, curve("mid", ploidy, "power_depth"), "--", color=col, lw=1)
    e.plot([], [], "-", color="0.4", lw=1.5, label="depth + allele balance")
    e.plot([], [], "--", color="0.4", lw=1, label="depth only")
    e.axhline(0.8, ls=":", color="0.5")
    e.set_xscale("log"); e.set_xticks(xs); e.set_xticklabels([f"{x:g}" for x in xs])
    e.set(xlabel="Aneuploid cells in sample (%)", ylabel="P(aneuploidy detected)", ylim=(0, 1.03))
    e.legend(frameon=False, fontsize=7, loc="lower right", bbox_to_anchor=(1.0, 0.0))
    for x, lab in zip((a, b, c, d, e), "abcde"):
        x.spines[["top", "right"]].set_visible(False)
        x.text(-0.22 if lab in "abc" else -0.14, 1.03, f"({lab})", transform=x.transAxes, fontsize=10, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1_model_sim.png"), dpi=300)
    print("saved", os.path.join(OUT, "fig1_model_sim.png"))

if __name__ == "__main__":
    main()
