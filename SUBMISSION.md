# Submission (copy-paste ready)

**Title:** Runtime claim of Fig. 1, arXiv:2508.16007v2 (LPRMono vs GREEDY on CIFAR-10, m = 3): falsified under a standard GREEDY implementation

**Paper:** Han, Esmaeili, Albert & Xu, "Data Auctions for Retrieval Augmented Generation", https://arxiv.org/abs/2508.16007v2. Claim: Figure 1, p. 11.

**Claim:** On CIFAR-10 embedding instances with m = 3 buyers, LPRMono (LP solve + randomized rounding + data burning) runs much faster than GREEDY at every database size n. Approximate plot readings of log(runtime, s), LPRMono / GREEDY: n=1,000: −0.7 / 1.3; n=5,000: 1.9 / 4.9; n=20,000: 4.65 / 8.2 (≈ 20–35× if natural log).

**Verdict:** FALSIFIED. On identical instances, the paper's own GREEDY (Example 1: visit points in order, give each to the buyer with the largest marginal coverage gain), implemented with the same precomputed neighbour lists that the LP needs, is faster than LPRMono at every n we tested, and the gap grows from n = 1,000 to 5,000. The paper's ordering appears only against a naive GREEDY that recomputes all n distances at every step.

**Results** (seconds, single thread; 50 instances per n; 95% t-intervals; ratios are paired geometric means over instances):

| n | LPRMono mean [95% CI] | GREEDY mean [95% CI] | LPRMono ÷ GREEDY [95% CI] | GREEDY faster on | naive GREEDY mean |
|---:|---:|---:|---:|---:|---:|
| 1,000 | 0.27 [0.20, 0.34] | 0.028 [0.026, 0.029] | 5.6× [4.1, 7.6] | 48/50 | 1.16 |
| 5,000 | 34.1 [11.8, 56.4] | 0.22 [0.19, 0.25] | 26× [15, 44] | 50/50 | 36.1 |
| 20,000 † | 136 [45, 227] | 0.62 [0.52, 0.71] | 21× [7, 59] | 24/24 | 560 (3 inst.) |

- **End to end** (neighbour construction, 0.095 / 2.6 / 32.9 s, charged to both): GREEDY still wins 2.3× / 4.1× / 2.5×. A low-memory blocked GREEDY computing its own distances (29.7 s at n = 20,000, all 50 instances) beats neighbours + LPRMono on every instance at n = 5,000 and 20,000.
- **Naive GREEDY** (O(n²d)) has natural-log means 0.14 / 3.59 / 6.33, the same shape as the paper's GREEDY. Even this is not clearly slower than LPRMono at n = 5,000: ratio of means 1.06×, LPRMono slower on 11/50 instances.
- Our "neighbours + LPRMono" curve (ln −1.26 / 2.45 / 4.41) is close to the paper's LPRMono readings (−0.7 / 1.9 / 4.65). This suggests, but does not prove, that the paper timed neighbour construction inside LPRMono and used a naive GREEDY.
- **Sanity checks:** GREEDY welfare / LP optimum 0.979 / 0.983 / 0.985 (paper Table 1: 0.987); LPRMono expected welfare / LP = 0.6321 = 1 − 1/e (paper: 0.6322). All three GREEDY implementations gave identical allocations on all 228 comparisons.

† n = 20,000 is reduced scale: 25/50 instances (the dense, large-α ones) do not fit in 3 GB RAM; LPRMono was measured on 24, GREEDY on 25, blocked GREEDY on all 50, naive GREEDY on 3. The fitting subset is the sparser one, so LPRMono's mean there is biased low (in its favour).

**Setup:** CIFAR-10 ResNet-50 embeddings (50,000 × 2048) from the source the paper cites (MatthewWilletts/Embeddings; the paper says "ResNet15", the repo's code uses ResNet-50), SHA-256-verified. Paper parameters: m = 3, Λ = {0, …, 0.9}, r_ij = α_i·R_c(j), α_i ~ U[0,1], R_c from 100 random points per class, class-wise weights normalised to sum 1, Euclidean distance, LP (3), LPR rounding, LPRMono burning with ρ_i = (1−1/e)·C̄_i/E[C_i]. 2-vCPU Intel Xeon 2.8 GHz, 3 GB RAM, Python 3.12, HiGHS (highspy 1.16.1), all single-threaded, one process per instance, nothing else running.

**Fairness to LPRMono:** HiGHS's default dual simplex stalls on some of these LPs (one ran 299 s where IPM needed 0.6 s). LPRMono is therefore charged the fastest of primal simplex / dual simplex / IPM per instance (escalating-cap race; the race overhead is not charged). Together with the n = 20,000 subset bias, this favours LPRMono, so the falsification is conservative.

**Not specified by the paper** (our documented choices): hardware, language, LP solver, threads, what the timer covers, log base (natural log is the only plausible one: log10 would put GREEDY at n = 20,000 at ≈ 5 years), how size-n instances are drawn (uniform random subset, seeds 0–49), GREEDY visiting order and tie-breaking. No author code exists.

**Deviations and limitations:** different hardware and solver (only ratios are comparable); n = 10,000 and 15,000 not run; n = 20,000 reduced as above; one rounding/burning sample per instance for timing (the paper's 150,000 trials are for welfare, not Fig. 1).

**Evidence:** https://github.com/Devyanand27/rag-auction-fig1-runtime-repro: REPORT.md (full report), code, raw per-instance runtimes / seeds / parameters / solver traces (`results/raw_n*.jsonl`, `results/supp_n*.jsonl`, `results/all_instances.csv`), allocations for all 150 instances (`results/alloc/`), summary tables with CIs, figure, logs, and SHA256SUMS for every committed file.

**Compute:** CPU only, ≈ 9 h wall on the 2-vCPU machine. No GPU, no paid compute.

## Likely reviewer questions

- **Is your GREEDY the paper's GREEDY?** Yes: the item-order rule of Example 1 (Lehmann–Lehmann–Nisan). Its allocations are identical across the three implementations; only the bookkeeping differs.
- **Isn't sharing neighbour lists unfair to GREEDY's baseline?** The LP needs the same lists to build its constraints. End to end, with list construction charged to both, GREEDY still wins on every n. The blocked GREEDY needs no lists at all and also wins.
- **Could a better LP solver change the verdict?** LPRMono already gets the per-instance best of three HiGHS algorithms. At n = 5,000 its median (8.6 s) is still ≈ 40× GREEDY's mean (0.22 s). A commercial solver would have to be ~25× faster to close the gap.
- **Why trust n = 20,000?** Treat it as indicative: half the instances, biased toward easy LPs. The verdict rests on the full 50-instance runs at n = 1,000 and 5,000.
