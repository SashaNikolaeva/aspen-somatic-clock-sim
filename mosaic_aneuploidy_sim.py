"""
How small a share of aneuploid cells can 80x WGS detect in one cambium sample?

Model (per sample):
  - 19 chromosomes, 301 Mb callable (same as somatic_clock_sim.py), 100-kb depth windows.
  - Mosaic aneuploidy: a fraction f of cells has one extra (gain) or one missing (loss)
    copy of ONE chromosome.  Copy number of that chromosome = P + s*f  (P = 2 or 3, s = +1/-1).
  - Signal 1, read depth: depth on that chromosome rises/falls by s*f/P.
  - Signal 2, allele balance at heterozygous SNPs, read in phased haplotype blocks (~1 Mb, from HiFi):
    the share of reads from the gained/lost homolog moves from 1/P to (1 + s*f)/(P + s*f).
  - Noise: window-level depth noise, a chromosome-wide depth bias per sample,
    over-dispersed allele counts, and a block-level allelic bias.  Each sample is compared with
    the other samples of its genet, so biases shared across samples cancel.
    Three noise levels (low / mid / high) because real values are unknown until we have data.
  - Detection: robust z-scores against the other 18 chromosomes of the same sample; thresholds set
    so that only 5% of normal (euploid) samples get a false call anywhere in the genome.
  - Power = share of simulated samples where the right chromosome is called.

Run: python3 mosaic_aneuploidy_sim.py   (about 1 min)
"""
import json, os
import numpy as np

P_ = dict(
    depth=80, n_chr=19, callable_mb=301, win_kb=100, block_mb=1.0,
    het_rate=1 / 200,          # GUESS: heterozygous SNPs per callable bp (aspen pi ~0.01; conservative)
    n_ref=17,                  # other samples of the same genet used as the reference
    reps=300, n_null=4000, fpr=0.05,
    fractions=[0.01, 0.02, 0.05, 0.10, 0.20, 0.50],
)
NOISE = {   # GUESSES, to be replaced with values measured from our own data
    "low":  dict(win_sd=0.02, chr_sd=0.0025, ab_infl=1.5, ab_block_sd=0.001),
    "mid":  dict(win_sd=0.03, chr_sd=0.005,  ab_infl=2.0, ab_block_sd=0.002),
    "high": dict(win_sd=0.05, chr_sd=0.010,  ab_infl=4.0, ab_block_sd=0.005),
}
REF = np.sqrt(1 + 1.57 / P_["n_ref"])   # extra noise from subtracting a median-of-17 reference


def robust_z(x, axis=-1):
    med = np.median(x, axis=axis, keepdims=True)
    mad = 1.4826 * np.median(np.abs(x - med), axis=axis, keepdims=True)
    return (x - med) / mad


def simulate(rng, n, ploidy, f, sign, nz):
    """Return depth z and allele-balance z for n samples x 19 chromosomes; target = chromosome 0."""
    C = P_["n_chr"]
    chr_mb = P_["callable_mb"] / C
    nw = int(chr_mb * 1000 / P_["win_kb"])
    nb = int(round(chr_mb / P_["block_mb"]))
    groups = 1 if ploidy == 2 else 3       # diploid: share of hap A; triploid: one group per homolog
    cn = np.full((n, C), float(ploidy)); cn[:, 0] += sign * f

    # ---- depth: mean log-ratio per chromosome
    sd = np.sqrt(nz["win_sd"] ** 2 / nw + nz["chr_sd"] ** 2) * REF
    x = np.log(cn / ploidy) + rng.normal(0, sd, (n, C))
    z_depth = robust_z(x)

    # ---- allele balance in phased blocks
    snps_per_group = chr_mb * 1e6 / nb * P_["het_rate"] / groups
    reads = snps_per_group * P_["depth"]
    p0 = 1 / ploidy
    sd_ab = np.sqrt(p0 * (1 - p0) / reads * nz["ab_infl"] + nz["ab_block_sd"] ** 2) * REF
    p = np.full((n, C, nb, groups), p0)
    tgt = rng.integers(0, ploidy, n)       # which homolog is gained/lost
    for g in range(groups):
        hit = (tgt == g) if groups > 1 else (tgt == 0)
        p[:, 0, :, g] = np.where(hit[:, None], (1 + sign * f) / (ploidy + sign * f), 1 / (ploidy + sign * f))
    obs = p + rng.normal(0, sd_ab, p.shape)
    zz = ((obs - p0) / sd_ab) ** 2              # squared z: works without knowing block orientation
    m = zz.reshape(n, C, -1).mean(axis=2)
    df = nb * groups
    z_ab = (m / np.median(m, axis=1, keepdims=True) - 1) * np.sqrt(df / 2)
    return z_depth, z_ab


def run():
    rng = np.random.default_rng(2026)
    out = {"params": P_, "noise": NOISE, "results": []}
    for nzname, nz in NOISE.items():
        for ploidy in (2, 3):
            zd0, za0 = simulate(rng, P_["n_null"], ploidy, 0.0, 1, nz)
            # thresholds: each test gets half the 5% genome-wide false-positive budget
            Td = np.quantile(np.abs(zd0).max(axis=1), 1 - P_["fpr"] / 2)
            Ta = np.quantile(za0.max(axis=1), 1 - P_["fpr"] / 2)
            fp = np.mean((np.abs(zd0).max(axis=1) > Td) | (za0.max(axis=1) > Ta))
            for sign, ev in ((1, "gain"), (-1, "loss")):
                for f in P_["fractions"]:
                    zd, za = simulate(rng, P_["reps"], ploidy, f, sign, nz)
                    d = np.abs(zd[:, 0]) > Td; a = za[:, 0] > Ta
                    out["results"].append(dict(noise=nzname, ploidy=ploidy, event=ev, f=f,
                        power_depth=float(d.mean()), power_ab=float(a.mean()),
                        power_any=float((d | a).mean()), false_pos=float(fp)))
    return out


def limit(rows, key="power_any", target=0.8):
    ok = [r["f"] for r in sorted(rows, key=lambda r: r["f"]) if r[key] >= target]
    return min(ok) if ok else None


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    od = os.path.join(here, "results"); os.makedirs(od, exist_ok=True)
    res = run()
    json.dump(res, open(os.path.join(od, "mosaic_aneuploidy_results.json"), "w"), indent=1)
    L = ["# Mosaic aneuploidy detection (80x WGS, one cambium sample)", "",
         f"{P_['reps']} simulated samples per cell; genome-wide false-positive rate set to {P_['fpr']:.0%}.", "",
         "| noise | ploidy | event | " + " | ".join(f"{int(f*100)}%" for f in P_["fractions"]) + " | false pos | 80% limit (depth only) | 80% limit (depth + allele balance) |",
         "|---" * (6 + len(P_["fractions"])) + "|"]
    for nzname in NOISE:
        for ploidy in (2, 3):
            for ev in ("gain", "loss"):
                rows = [r for r in res["results"] if r["noise"] == nzname and r["ploidy"] == ploidy and r["event"] == ev]
                rows.sort(key=lambda r: r["f"])
                L.append(f"| {nzname} | {ploidy}n | {ev} | " + " | ".join(f"{r['power_any']:.2f}" for r in rows)
                         + f" | {rows[0]['false_pos']:.3f} | {limit(rows, 'power_depth')} | {limit(rows)} |")
    open(os.path.join(od, "MOSAIC_SUMMARY.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))
