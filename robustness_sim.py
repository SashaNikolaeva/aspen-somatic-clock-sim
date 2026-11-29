#!/usr/bin/env python3
"""
Robustness checks for the somatic-clock design (critical review, 29 Nov 2026).

Fix 1 - counting error. The proposal says we count three radial files per side and
"carry the counting error into the model". Here each sample's cell count is the
geometric mean of 3 radial-file counts; the per-sample error sd is estimated from the
spread among files (pooled over all samples), and the fit integrates over the
unknown true count (errors-in-variables, Monte Carlo integration with common random
numbers). Compared with the original fit, which treats counts as exact.

Fix 3 - stress tests the original simulation did not include:
  * south side grows faster on average (cells made and warmth go together),
  * extra damage on the south side that the model does not know about (UV),
  * wrong temperature sensitivity of damage (true Q10 = 2.5, model assumes 2.0).
A "side-robust" fit adds a free south-side damage term (b_s * Y * south) so any
unmeasured south-side damage is absorbed instead of being blamed on division.

Fits compared on the same simulated datasets:
  naive    : original model, counts exact
  eiv      : counting error integrated out
  eiv_side : eiv + free south-side damage term

Run: python3 robustness_sim.py [--quick]   -> results/ROBUSTNESS.md, results/robustness_results.json
"""
import argparse, json, os, time
import numpy as np
from multiprocessing import Pool
from scipy.optimize import minimize
from scipy.stats import chi2
from scipy.special import logsumexp
import somatic_clock_sim as S

P = S.P
K_DRAWS = 64                     # Monte Carlo draws for the latent true counts
N_FILES = 3                      # radial files counted per side

SCENARIOS = {
    # name: south growth bias (log), extra south damage factor, true Q10
    "baseline":  dict(south_mu=0.0,  uv=1.0, q10_true=2.0),
    "realistic": dict(south_mu=0.15, uv=1.2, q10_true=2.5),
}


def damage_q(T, q10):
    return np.exp(np.log(q10) / 10 * (T - P["t_mean"]))


def simulate_ramet(rng, yrs, T, ploidy, sc):
    """Like S.simulate_ramet, plus: south growth bias, true vs assumed damage."""
    age = rng.integers(P["age_min"], P["age_max"] + 1)
    birth = P["sampling_year"] - age
    H = S.height(age)
    heights = [P["h_base"], P["h_mid_frac"] * H, P["h_crown_frac"] * H]
    cell_f = 1.0 if ploidy == 2 else P["triploid_cell_factor"]
    D, Ytrue, Yassumed, south = [], [], [], []
    for h in heights:
        y0 = birth + int(np.ceil(S.time_at_height(h)))
        sel = yrs >= y0
        Ty = T[sel]
        k = np.arange(sel.sum())
        age_trend = 0.6 + 0.8 * np.exp(-k / 40)
        side_logdiff = rng.normal(sc["south_mu"], P["side_sd"])     # >0: south grows more
        for side, dT in (("A", P["t_south"]), ("B", 0.0)):
            g = np.exp(+side_logdiff / 2 if side == "A" else -side_logdiff / 2)
            cells = (P["cells_per_year"] * cell_f * g * age_trend
                     * S.hump(Ty + dT) / S.hump(P["t_mean"])
                     * rng.lognormal(0, P["ring_noise_sd"], len(Ty)))
            D.append(cells.sum())
            uv = sc["uv"] if side == "A" else 1.0
            Ytrue.append(uv * damage_q(Ty + dT, sc["q10_true"]).sum())
            Yassumed.append(S.damage(Ty + dT).sum())                 # what the model uses
            south.append(1.0 if side == "A" else 0.0)
    return np.array(D), np.array(Ytrue), np.array(Yassumed), np.array(south)


def simulate_study(rng, n, truth, ploidy, u_d, u_t, sens, sc, count_sd):
    yrs, T = S.temperature_series(rng)
    file_sd = count_sd * np.sqrt(N_FILES)          # so the 3-file mean has sd = count_sd
    rows = []
    for _ in range(n):
        D, Yt, Ya, so = simulate_ramet(rng, yrs, T, ploidy, sc)
        m = rng.lognormal(0, P["ramet_rate_sd"])
        div, tim = u_d * D, u_t * Yt
        rate = {"division": div, "time": tim, "mixed": 0.5 * div + 0.5 * tim}[truth]
        lam = m * sens * ploidy * S.G * rate * rng.lognormal(0, P["sample_sd"], 6)
        M = rng.poisson(lam) + rng.poisson(P["fp_per_sample"], 6)
        files = np.log(D)[:, None] + rng.normal(0, file_sd, (6, N_FILES)) if file_sd > 0 \
            else np.repeat(np.log(D)[:, None], N_FILES, 1)
        rows.append((M, files, Ya, so))
    return rows


def fit(rows, mode, rng):
    M = np.array([r[0] for r in rows], float)
    F = np.array([r[1] for r in rows])                              # (n, 6, files)
    Y = np.array([r[2] for r in rows]); SO = np.array([r[3] for r in rows])
    logD = F.mean(2)
    # pooled within-sample spread of log file counts -> error sd of the 3-file mean
    s2 = ((F - logD[..., None]) ** 2).sum() / (F.shape[0] * F.shape[1] * (N_FILES - 1))
    se = np.sqrt(s2 / N_FILES)
    Dh = np.exp(logD); sD, sY = Dh.mean(), Y.mean()
    Dh, Yn = Dh / sD, Y / sY
    use_err = mode in ("eiv", "eiv_side") and se > 0
    Z = rng.standard_normal((K_DRAWS, 1, 6)) if use_err else np.zeros((1, 1, 6))
    E = np.exp(se * Z) if use_err else np.ones_like(Z)              # (K,1,6)
    n_par = 3 if mode == "eiv_side" else 2

    def nll(theta, mask):
        a = np.exp(theta[0]) * mask[0]; b = np.exp(theta[1]) * mask[1]
        bs = np.exp(theta[2]) * mask[2] if n_par == 3 else 0.0
        w = a * Dh[None] * E + b * Yn[None] + bs * (Yn * SO)[None] + 1.0   # (K,n,6)
        lp = np.log(w / w.sum(2, keepdims=True))
        ll = (M[None] * lp).sum(2)                                   # (K,n)
        return -(logsumexp(ll, axis=0) - np.log(ll.shape[0])).sum()

    def best(mask):
        out = None
        for s in ((0, 0, -2), (2, -2, -2), (-2, 2, -2), (3, 3, 0)):
            x0 = np.array(s[:n_par], float)
            r = minimize(nll, x0, args=(mask,), method="L-BFGS-B", bounds=[(-8, 12)] * n_par)
            if out is None or r.fun < out.fun:
                out = r
        return out

    full = best((1, 1, 1)); no_a = best((0, 1, 1)); no_b = best((1, 0, 1))
    th = full.x
    a, b = np.exp(th[0]), np.exp(th[1]); bs = np.exp(th[2]) if n_par == 3 else 0.0
    w = a * Dh + b * Yn + bs * Yn * SO + 1.0
    Ex = M.sum(1, keepdims=True) * w / w.sum(1, keepdims=True)
    df = M.size - M.shape[0] - n_par
    phi = max(1.0, ((M - Ex) ** 2 / np.maximum(Ex, 1e-9)).sum() / df)
    lr_a = max(0.0, 2 * (no_a.fun - full.fun)) / phi
    lr_b = max(0.0, 2 * (no_b.fun - full.fun)) / phi
    return 0.5 * chi2.sf(lr_a, 1), 0.5 * chi2.sf(lr_b, 1)


def task(args):
    seed, n, truth, ploidy, u_d, sens, scname, count_sd, reps = args
    rng = np.random.default_rng(seed)
    out = {m: {"div": [], "heat": []} for m in ("naive", "eiv", "eiv_side")}
    for _ in range(reps):
        rows = simulate_study(rng, n, truth, ploidy, u_d, P["u_year"], sens, SCENARIOS[scname], count_sd)
        for m in out:
            pa, pb = fit(rows, m, rng)
            out[m]["div"].append(pa < 0.05); out[m]["heat"].append(pb < 0.05)
    return dict(n=n, truth=truth, ploidy=ploidy, scenario=scname, count_sd=count_sd,
                **{f"{m}_{k}": float(np.mean(v)) for m, d in out.items() for k, v in d.items()})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    sens = S.sensitivity(2, np.random.default_rng(7))
    u_d = S.calibrate_u_d()
    reps = 20 if a.quick else 200
    Ns = [12] if a.quick else [12, 24]
    jobs, seed = [], 9000
    for scname in SCENARIOS:
        for n in Ns:
            for truth in ("division", "time", "mixed"):
                seed += 1; jobs.append((seed, n, truth, 2, u_d, sens, scname, 0.10, reps))
    # counting-error sweep (baseline scenario, division truth: false heat; time truth: false division)
    for cs in (0.0, 0.05, 0.20):
        for truth in ("division", "time"):
            seed += 1; jobs.append((seed, 24 if not a.quick else 12, truth, 2, u_d, sens, "baseline", cs, reps))
    with Pool(min(8, os.cpu_count())) as pool:
        res = pool.map(task, jobs)
    od = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    json.dump(dict(scenarios=SCENARIOS, reps=reps, results=res),
              open(os.path.join(od, "robustness_results.json"), "w"), indent=1)
    L = ["# Robustness checks (diploid, 10% counting error unless stated)", "",
         f"{reps} simulated datasets per row. Cells = share of datasets with p < 0.05.",
         "Division column: power when division is real; false positive when truth = time.",
         "Heat column: false positive when truth = division.", "",
         "| scenario | count error | ramets | truth | naive div | naive heat | eiv div | eiv heat | eiv_side div | eiv_side heat |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(res, key=lambda r: (r["scenario"], r["count_sd"], r["n"], r["truth"])):
        L.append(f"| {r['scenario']} | {r['count_sd']:.2f} | {r['n']} | {r['truth']} | "
                 f"{r['naive_div']:.2f} | {r['naive_heat']:.2f} | {r['eiv_div']:.2f} | {r['eiv_heat']:.2f} | "
                 f"{r['eiv_side_div']:.2f} | {r['eiv_side_heat']:.2f} |")
    open(os.path.join(od, "ROBUSTNESS.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L)); print(f"done in {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
