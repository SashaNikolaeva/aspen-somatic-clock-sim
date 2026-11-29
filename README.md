# Does warming speed up the somatic mutation clock in clonal aspen?

Simulations for Sasha Nikolaeva's Simons Postdoctoral Fellowship in Plant Biology proposal (2027, sponsor Ben Blonder, UC Berkeley).

**Authorship.** The code in this repository was written by Claude (Anthropic's AI assistant), working with Sasha Nikolaeva. Sasha set the scientific question, the field design and the constraints; Claude wrote the simulations, ran them, reviewed them critically and fixed the problems that review found. The purpose is to check whether the sampling design can answer the question before any trees are cut, and to show where it could fail.

## The question

A clonal aspen genet can live for thousands of years. Its stems (ramets) keep making new cells, and every cell division is a chance to copy DNA wrong. DNA is also damaged just by sitting in a living cell, and that damage rises with temperature. The question is: do somatic mutations in a tree follow the number of cells it made (a **division clock**) or the years it lived and the damage it took (a **time clock**)? If it is division, then anything that speeds growth, including warming and forest management, also speeds genome change.

The test is inside one stem. At a given height, the south and north sides of a stem formed at the same time and share a genotype, but they make different numbers of cells. If division sets the pace, the side that made more cells should carry more new mutations. Each cambium sample gives three numbers: mutations found (M), cells made (D, counted from the tree rings), and years weighted by expected DNA damage (Y). The model is

    expected M = u_d * D + u_t * Y + false calls

where u_d is the mutation rate per cell made and u_t is the mutation rate per damage-weighted year.

## What is in here

| Script | What it does | Figure |
|---|---|---|
| `somatic_clock_sim.py` | The original power simulation: Lake Tahoe site, 3 heights x 2 sides per ramet, whole genomes at 80x. How often is a division effect detected when division, time, or both drive mutation? | Fig. 1a, 1b |
| `robustness_sim.py` | A stress test of the first simulation. It adds the counting error from three radial files to the model, and a separate damage term for the south side. It also asks what happens if the south side grows faster and gets extra damage (UV) that is not measured. | Fig. 1c, 1d |
| `robustness_curve.py` | The power curve (4 to 32 ramets) with the corrected model under that stress scenario. | Fig. 1c |
| `mosaic_aneuploidy_sim.py` | How small a share of aneuploid cells can be detected in one 80x cambium sample, using read depth alone (as in Nikolaeva et al.'s redwood work) or read depth plus allele balance at phased heterozygous sites. | Fig. 1e |
| `make_fig1.py` | Draws Figure 1 of the proposal from the saved results. | Fig. 1 |

All saved outputs are in `results/`: the JSON files, short summaries (`SUMMARY.md`, `ROBUSTNESS.md`, `MOSAIC_SUMMARY.md`), and the figures.

## How to run it

Tested with Python 3.11, numpy 1.26, scipy 1.17 and matplotlib 3.10.

    pip install -r requirements.txt
    python3 somatic_clock_sim.py          # about a minute on 8 cores (--quick for a smoke test)
    python3 robustness_sim.py             # about 3-4 minutes
    python3 robustness_curve.py           # about 4 minutes
    python3 mosaic_aneuploidy_sim.py      # a few seconds
    python3 make_fig1.py                  # redraws Figure 1 from results/

Seeds are fixed, so the numbers in `results/` should reproduce exactly.

## Findings

- **The first version of the analysis had two problems.** When cell counts were treated as exact, a 10% counting error made the model see a heat effect that was not there in 21-35% of simulated studies. And if the south side of a stem is both warmer and faster-growing, with extra UV damage that the model does not include, the original analysis found a division effect that was not there in about half of the studies.
- **The fix works.** Carrying the counting error into the model (estimated from three radial files per side) brings false heat detection down to 6-9%. Adding a separate south-side damage term brings false division detection down to 5-13%.
- **With the corrected model and the stress scenario**, 12 ramets per cytotype detect a division-only clock in more than 95% of simulated studies, and an equal mix of division and time in about 70% (about 85% with 24 ramets).
- **Counting error has to stay small.** At 20% error, false heat detection is still about 40% even with the correction. This is why the design counts three radial files per side.
- **Aneuploidy:** read depth alone finds an extra or missing chromosome once it is in about 10% (diploid) to 20% (triploid) of the cells. Adding allele balance at phased sites brings this down to about 2-5% of cells.

## Open assumptions

Every number marked `GUESS` in the code is an assumption to be replaced with data from the first year of the project. The ones that matter most:

- **How different the two sides of a stem are** (`side_sd`). Most of the power comes from this difference, and it has not been measured in aspen yet.
- **Whether cambial mutations are detectable** (`p_clonal`, `f_min`). A cambium sample holds many stem cells. If most new mutations sit in only a few of them, they stay below what 80x sequencing can call. This is why the proposal sequences one stem first.
- **The aneuploidy simulation is a statistical model, not simulated reads.** It assumes perfect phasing within 1 Mb blocks and whole-chromosome events only, so the 2-5% limit is a best case.
- **"24 ramets" means 24 ramets of one cytotype.** A pooled run of 12 diploid and 12 triploid ramets has not been done yet.
- **The pollen part of `somatic_clock_sim.py` still models one branch per ramet.** The proposal now uses two branches (low and high). This part does not feed any number in the proposal.

Corrections and questions are welcome; please open an issue.
