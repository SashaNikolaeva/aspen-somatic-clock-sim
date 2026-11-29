#!/usr/bin/env python3
"""Fig. 1c power curve with the corrected fit (eiv_side) under the 'realistic' stress
scenario (south grows more, unmodelled south UV, true Q10 2.5), 10% counting error."""
import json, os, numpy as np
from multiprocessing import Pool
import somatic_clock_sim as S, robustness_sim as R
def main():
    sens = S.sensitivity(2, np.random.default_rng(7)); u_d = S.calibrate_u_d()
    jobs, seed = [], 12000
    for n in (4, 8, 12, 16, 24, 32):
        for truth in ("division", "time", "mixed"):
            seed += 1; jobs.append((seed, n, truth, 2, u_d, sens, "realistic", 0.10, 200))
    with Pool(8) as p: res = p.map(R.task, jobs)
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "robust_curve.json"), "w"), indent=1)
    for r in sorted(res, key=lambda r: (r["truth"], r["n"])):
        print(r["truth"], r["n"], "eiv_side div", r["eiv_side_div"], "naive div", r["naive_div"])
if __name__ == "__main__": main()
