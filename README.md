# Reproduction of Fig. 1 (runtime), arXiv:2508.16007v2 — "Data Auctions for Retrieval Augmented Generation"

**Claim tested:** on CIFAR-10 embedding instances with m = 3 buyers, LPRMono (LP + randomized
rounding + data burning) runs much faster than GREEDY at every database size n.

**Verdict: falsified.** The paper's own item-order GREEDY, implemented with the same
precomputed neighbour lists that the LP needs, is faster than LPRMono at every n we tested
(paired geometric-mean speedup: 5.6× at n=1,000, 26× at 5,000, 21× at 20,000). The paper's
ordering appears only against a naive GREEDY that recomputes all distances at every step.

| n | LPRMono mean s [95% CI] | GREEDY mean s [95% CI] | naive GREEDY mean s |
|---:|---:|---:|---:|
| 1,000 | 0.27 [0.20, 0.34] | 0.028 [0.026, 0.029] | 1.16 |
| 5,000 | 34.1 [11.8, 56.4] | 0.22 [0.19, 0.25] | 36.1 |
| 20,000 † | 136 [45, 227] | 0.62 [0.52, 0.71] | 560 (3 inst.) |

50 instances per n; † reduced scale at n = 20,000 (24–25 of 50 instances fit in 3 GB RAM;
the subset is biased in LPRMono's favour). Full details, assumptions and deviations:
[REPORT.md](REPORT.md). Submission text: [SUBMISSION.md](SUBMISSION.md).

![runtime](results/fig_runtime.png)

## Reproduce

```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python prepare_data.py   # downloads + SHA-256-verifies the embeddings
./run_all.sh && ./run_supp.sh && .venv/bin/python analyze.py
sha256sum -c SHA256SUMS            # verify committed files
```

No official author code exists; everything here is an independent implementation.
