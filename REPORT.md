# Fig. 1 runtime claim — "Data Auctions for Retrieval Augmented Generation" (arXiv:2508.16007v2)

**Claim tested.** Fig. 1 (p. 11): on CIFAR-10 embedding instances with m = 3 buyers, LPRMono
(LP + randomized rounding + data burning) runs much faster than GREEDY at every n
(approx. log-runtime readings: n=1000: −0.7 vs 1.3; n=5000: 1.9 vs 4.9; n=20000: 4.65 vs 8.2).

## Verdict: falsified as an algorithmic claim (the ordering depends on the GREEDY implementation)

On identical instances, a standard implementation of the paper's own GREEDY (Example 1:
visit points in order, give each to the buyer with the largest marginal coverage gain) is
**faster** than LPRMono at every n we tested, and the gap grows with n:

| n | instances (LPRMono / GREEDY) | LPRMono mean s [95% CI] | GREEDY mean s [95% CI] | LPRMono ÷ GREEDY, paired geo-mean [95% CI] | GREEDY faster on |
|---:|:---:|---:|---:|---:|---:|
| 1,000 | 50 / 50 | 0.274 [0.204, 0.344] | 0.0276 [0.0264, 0.0288] | 5.6× [4.1, 7.6] | 48/50 |
| 5,000 | 50 / 50 | 34.1 [11.8, 56.4] | 0.220 [0.187, 0.253] | 26× [15, 44] | 50/50 |
| 20,000 | 24 / 25 † | 136 [45, 227] | 0.616 [0.519, 0.713] | 21× [7, 59] | 24/24 |

Both columns use the *same* precomputed neighbourhood lists N_i(j) (the LP needs them too);
building them is timed separately (`pre`: 0.095 s, 2.6 s, 32.9 s). End to end, with neighbour
construction charged to both, GREEDY still wins 2.3×, 4.1×, 2.5× (paired geo-mean;
GREEDY faster on 48/50, 50/50 and 24/24 instances). A memory-light blocked GREEDY that computes its own
distances (29.7 s mean at n=20000, all 50 instances) beats neighbours+LPRMono end to end on
every instance at n = 5000 and 20000 (geo-mean 5.7× and 2.8×), and on 37/50 at n = 1000.

The paper's ordering appears only against a **naive GREEDY** that recomputes the distance
vector from each point to all n points at every step (O(n²d) with matrix–vector products):

| n | naive GREEDY mean s | ln(mean) | LPRMono ln (mean of ln) | paper GREEDY / LPRMono readings |
|---:|---:|---:|---:|---|
| 1,000 | 1.16 (50 inst.) | 0.14 | −1.88 | 1.3 / −0.7 |
| 5,000 | 36.1 (50 inst.) | 3.59 | 1.62 | 4.9 / 1.9 |
| 20,000 | 560 (3 inst. ‡) | 6.33 | 2.45 † | 8.2 / 4.65 |

Naive GREEDY ÷ LPRMono (paired): 7.6× at n=1000, 7.1× (geo-mean) but only 1.06× by ratio of
means at n=5000 (LPRMono slower on 11/50 instances). So even the naive implementation is not
"much faster" than LPRMono on mean runtime at n = 5000. The paper's numbers are consistent
with (but do not prove) a naive GREEDY and with LPRMono timed *including* neighbour
construction: our "neighbours + LPRMono" curve (ln −1.26, 2.45, 4.41) lies close to the
paper's LPRMono readings (−0.7, 1.9, 4.65).

Because the speed advantage reverses under a reasonable, allocation-identical GREEDY (all
GREEDY variants produce byte-identical allocations on every instance compared), the claim as
stated ("LPRMono runs much faster than GREEDY") does not hold as a property of the algorithms.
It can be true only for particular implementations, which the paper does not specify.

† n = 20000: only 25/50 instances fit in this machine's 3 GB RAM with neighbour lists, and 24
of those fit the LP (one more exceeded the LP cap). These are the *sparser* (smaller α)
instances, so the LPRMono mean at n = 20000 is biased **low** (in LPRMono's favour). The
blocked GREEDY ran on all 50 and its mean barely depends on the subset (29.7 s all vs
29.3 s on the LP subset).
‡ naive GREEDY at 20000 on seeds 0–2 only (≈9.5 min each); its runtime is nearly
instance-independent (CI ±2%), so 3 instances suffice for the mean, but no paired ratio with
LPRMono exists at 20000 (seeds 0–2 were too dense for the LP here).

Figure: `results/fig_runtime.png` (our curves with 95% CI vs. the paper's readings).

## Paper details resolved / unresolved

From the paper (Sec. 5, p. 9–11; App. F):
- CIFAR-10 embeddings downloaded from MatthewWilletts/Embeddings [42]: 50,000 × 2048. The
  repo's code builds them with Keras **ResNet-50** (ImageNet weights, `include_top=False`,
  avg-pool, 32×32 inputs); the paper's reference says "ResNet15". We used the same file
  (Dropbox link in the repo, still live; sha256 of npz: d48f4bb1a27fbafb7fe26427c8210b93ac41d8e693bb43c71ae12b72d26e9b3c).
- Euclidean distance; m = 3; Λ = {0, 0.1, …, 0.9}, θ_i uniform on Λ; r_ij = α_i·R_c(j),
  α_i ~ U[0,1]; R_c = mean pairwise distance among 100 random points of class c; w_ij equal
  within a class, U[0,1] per (buyer, class), normalised to Σ_j w_ij = 1.
- LP (3), LPR rounding (independent per point, P(j→i) = X̄_ij), LPRMono burning with
  ρ_i = (1−1/e)·C̄_i / E[C_i] and E[C_ij] from Lemma 3.5 eq. (4).
- GREEDY: item-order greedy of Example 1 (Lehmann–Lehmann–Nisan, 1/2-approx.).
- 50 random instances per n; curves = means with 95% CI; n ∈ {1000, 5000, 10000, 15000, 20000}.

**Not specified by the paper** (our choices, labelled ASSUMPTION in `auction.py`):
- Hardware, language, LP solver, threads, what the timer covers (neighbour construction
  included or not), whether the curve is mean of log or log of mean.
- **Log base**: not stated. Natural log is most plausible (log10 would make GREEDY at
  n=20000 take 10^8.2 s ≈ 5 years; log2 would give 294 s / 25 s). We report natural logs.
- How an instance of size n is drawn (we use a uniform random n-subset of the 50k train
  embeddings, seed = instance index 0–49); whether R_c uses the subset (we do) or the full set;
  GREEDY's visiting order (index order of the random subset) and tie-breaking (lowest buyer).
- No author code exists (none found; paper links none).

## Implementation and measurement

- `auction.py`: instance generation, neighbour lists (exact blockwise distances, float64),
  LP built directly in CSC and solved with HiGHS via highspy 1.16.1, rounding, E[C_i], burning;
  GREEDY (shared neighbour lists, CSR→CSC transpose included in its time), naive GREEDY,
  blocked GREEDY.
- LP solver, chosen to be **generous to LPRMono**: HiGHS dual simplex (its default) stalls on
  some instances (n=1000 seed 25: dual simplex hit a 120 s limit, IPM and primal simplex solved it in 0.6 s;
  `logs/solver_probe_n1000.log`). We therefore time LPRMono with a *virtual best solver*: an
  escalating race (caps 1, 2, 4, … s) over primal simplex, dual simplex and IPM; the
  fastest finisher's own time is recorded (the exact per-instance minimum). The race overhead is
  **not** charged to LPRMono. Simplex needs ~120 B per nonzero in HiGHS (n=5000 seed 4, 14M
  nnz: dual 2.5 GB peak, IPM 1.7 GB), so above 1.5e7 neighbour nonzeros only IPM is used.
  Best solver counts: n=1000 dual 43 / ipm 5 / primal 2; n=5000 dual 28 / ipm 13 / primal 9;
  n=20000 ipm 18 / dual 6. All recorded LPs reached status Optimal.
- Machine: 2 vCPU Intel Xeon @ 2.80 GHz, 3 GB RAM, no swap; Python 3.12.3, numpy 2.5.5,
  scipy 1.18.1, highspy 1.16.1; `OMP/OPENBLAS/MKL_NUM_THREADS=1`, HiGHS threads=1; one process per
  instance, run sequentially with nothing else running; the order of LPRMono/GREEDY alternates
  by seed; `time.perf_counter`.
- Memory caps (3 GB machine): instance skipped if neighbour nnz > 4e7; LP skipped if > 3e7.
  Triggered only at n = 20000 (25 and 26 instances respectively).
- Sanity checks: GREEDY welfare / LP optimum = 0.979, 0.983, 0.985 (paper Table 1 CIFAR:
  0.987); LPRMono expected welfare / LP = 0.6321 = 1−1/e on every n (paper: 0.6322).
  Naive, blocked and shared-neighbour GREEDY allocations were identical wherever compared
  (125 blocked-vs-shared, 100 naive-vs-shared, 3 blocked-vs-naive comparisons).

## Deviations from the paper

1. Different (unknown) hardware and solver; absolute times are not comparable, only ratios.
2. n ∈ {1000, 5000, 20000}; 10000 and 15000 not run (time budget).
3. n = 20000: 25/50 instances (dense, large-α) do not fit in 3 GB for the neighbour-list
   algorithms; LPRMono measured on 24, GREEDY on 25, blocked GREEDY on all 50, naive on 3.
   This is a reduced-scale result at n = 20000, biased in LPRMono's favour.
4. LPRMono timed with an oracle-best LP solver per instance (favours LPRMono).
5. Rounding/burning sampled once per instance for timing (the paper's 150,000 rounding trials
   are for welfare estimation, not Fig. 1).

## Files

Repository: https://github.com/Devyanand27/rag-auction-fig1-runtime-repro (paths relative to its root).

- Code: `auction.py`, `bench.py` (main benchmark), `supp.py` (blocked/naive GREEDY pass),
  `analyze.py`, `run_all.sh`, `run_supp.sh`, `prepare_data.py`; probes `probe.py`,
  `solver_probe.py`, `memprobe.py`.
- Raw runtimes (seconds), configs, seeds, θ, α, R_c, LP status, solver race, welfare:
  `results/raw_n{1000,5000,20000}.jsonl`; `results/supp_n*.jsonl`; merged
  `results/all_instances.csv`.
- Algorithm outputs (allocations: LPR rounded, LPRMono after burning, GREEDY, blocked/naive
  GREEDY, instance indices): `results/alloc/n{N}_s{seed}.npz` (150 files).
- Summary with means, 95% CIs (t-interval, on seconds and on ln seconds), speedups:
  `results/summary.csv`, `results/summary.md`; figure `results/fig_runtime.png`.
- Logs: `logs/run_all.log`, `logs/run_supp.log`, `logs/solver_probe_n*.log`;
  `logs/superseded/` holds an earlier aborted run (OOM / solver-stall issues; not used).
- Integrity: `SHA256SUMS` covers every committed file (`sha256sum -c SHA256SUMS`).
- Not committed: the embeddings (≈ 0.96 GB; fetched and checksum-verified by
  `prepare_data.py`) and the paper PDF (https://arxiv.org/abs/2508.16007v2).

Reproduce (≈ 9 h on a 2-vCPU / 3 GB machine):

```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python prepare_data.py
./run_all.sh
./run_supp.sh   # after run_all.sh has finished
.venv/bin/python analyze.py
```
