"""Instance generation, LPRMono and GREEDY for the RAG data auction
(Han, Esmaeili, Albert, Xu, arXiv:2508.16007v2, Sections 3-5).

Everything here is our own implementation; no author code exists.
Assumptions not fixed by the paper are marked ASSUMPTION.
"""
import time
import numpy as np
import scipy.sparse as sp
import highspy

M_BUYERS = 3
LAMBDA = np.round(np.arange(10) * 0.1, 1)  # {0, 0.1, ..., 0.9}
_EMB = None


def load_cifar(path="data/cifar10_x_train.npy"):
    """x_train / labels of the original npz (MatthewWilletts ResNet-50
    embeddings), re-saved as .npy so they can be memory-mapped (saves 0.4 GB
    RSS on this 3 GB machine; values identical)."""
    global _EMB
    if _EMB is None:
        _EMB = (np.load(path, mmap_mode="r"), np.load(path.replace("x_train", "y_train")))
    return _EMB


def make_instance(n, seed, m=M_BUYERS):
    """Paper Sec. 5. ASSUMPTION: an instance of size n is a uniformly random
    n-subset of the 50k CIFAR-10 train embeddings (paper does not say how
    subsets were drawn); R_c is computed from 100 random points of class c
    inside the instance."""
    X_all, y_all = load_cifar()
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(X_all), n, replace=False))
    X, y = X_all[idx], y_all[idx]
    theta = rng.choice(LAMBDA, size=m)                 # types uniform on Lambda
    alpha = rng.uniform(0, 1, size=m)                  # r_ij = alpha_i * R_c(j)
    R = np.zeros(10)
    for c in range(10):
        pts = np.flatnonzero(y == c)
        s = rng.choice(pts, min(100, len(pts)), replace=False)
        Z = X[s].astype(np.float64)
        sq = (Z * Z).sum(1)
        D = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * Z @ Z.T, 0))
        k = len(s)
        R[c] = D[np.triu_indices(k, 1)].mean()       # avg pairwise distance
    wc = rng.uniform(0, 1, size=(m, 10))               # per (buyer, class)
    w = wc[:, y]
    w = w / w.sum(1, keepdims=True)                    # sum_j w_ij = 1
    radius = alpha[:, None] * R[y][None, :]            # r_ij, shape (m, n)
    return dict(n=n, seed=seed, m=m, idx=idx, X=X, y=y, theta=theta,
                alpha=alpha, R=R, w=w, radius=radius)


class NnzCapExceeded(Exception):
    pass


def neighbor_matrices(inst, block=1024, nnz_cap=None):
    """A_i[j, j'] = 1 iff d(x_j, x_j') <= r_ij  (j' covers j for buyer i).
    Exact Euclidean distances, computed blockwise in float64 from float32 data.
    Returns list of m CSR matrices (rows = covered point j)."""
    X = inst["X"].astype(np.float64)
    sq = (X * X).sum(1)
    m, n = inst["m"], inst["n"]
    rows = [[] for _ in range(m)]
    cols = [[] for _ in range(m)]
    total = 0
    for s in range(0, n, block):
        e = min(n, s + block)
        D2 = sq[s:e, None] + sq[None, :] - 2.0 * (X[s:e] @ X.T)
        np.maximum(D2, 0, out=D2)
        for i in range(m):
            r = inst["radius"][i, s:e]
            rr, cc = np.nonzero(D2 <= (r * r)[:, None])
            rows[i].append((rr + s).astype(np.int32))
            cols[i].append(cc.astype(np.int32))
            total += len(rr)
        if nnz_cap is not None and total > nnz_cap:
            raise NnzCapExceeded(f"neighbour nnz > {nnz_cap:.3g} after {e}/{n} rows")
    A = []
    for i in range(m):
        r = np.concatenate(rows[i]); c = np.concatenate(cols[i])
        r = np.concatenate([r, np.arange(n, dtype=np.int32)])   # guarantee j in N_i(j)
        c = np.concatenate([c, np.arange(n, dtype=np.int32)])
        Ai = sp.csr_matrix((np.ones(len(r), dtype=np.float32), (r, c)), shape=(n, n))
        Ai.sum_duplicates(); Ai.data[:] = 1.0
        A.append(Ai)
    return A


# ---------------------------------------------------------------- LPRMono
def solve_lp(inst, A, threads=1, options=None):
    """LP (3): max sum_i theta_i sum_j w_ij Cbar_ij
       s.t. Cbar_ij - sum_{j' in N_i(j)} Xbar_ij' <= 0 ; sum_i Xbar_ij <= 1 ;
            0 <= Xbar, Cbar <= 1.
    Variable order: [X_0 (n), ..., X_{m-1}, C_0, ..., C_{m-1}].  Solved with
    HiGHS, single thread; `options` are extra HiGHS options (e.g. solver=ipm,
    time_limit).  Returns (Xbar, Cbar, objective, status, nnz, seconds) where
    seconds covers LP build + solve + solution extraction."""
    t0 = time.perf_counter()
    m, n = inst["m"], inst["n"]
    N = 2 * m * n
    # Constraint matrix built directly in CSC (int32 indices) to keep peak
    # memory low.  Rows: [cover rows of buyer 0 (n), ..., buyer m-1, assignment rows (n)].
    ptrs, inds, vals = [np.zeros(1, np.int64)], [], []
    for i in range(m):                     # X_i columns
        Ac = A[i].tocsc()
        cnt = np.diff(Ac.indptr)
        nnz = len(Ac.indices)
        idx = np.empty(nnz + n, np.int32); val = np.empty(nnz + n)
        col_of = np.repeat(np.arange(n), cnt)
        pos = np.arange(nnz) + col_of      # shift by one slot per earlier column
        idx[pos] = i * n + Ac.indices; val[pos] = -1.0
        last = Ac.indptr[1:] + np.arange(n)  # last slot of each column
        idx[last] = m * n + np.arange(n); val[last] = 1.0
        del Ac, col_of, pos
        ptrs.append(ptrs[-1][-1] + np.cumsum(cnt + 1)); inds.append(idx); vals.append(val)
    for i in range(m):                     # C_i columns: single +1 in cover row
        ptrs.append(ptrs[-1][-1] + np.arange(1, n + 1))
        inds.append((i * n + np.arange(n)).astype(np.int32)); vals.append(np.ones(n))
    start = np.concatenate(ptrs); index = np.concatenate(inds); value = np.concatenate(vals)
    del ptrs, inds, vals
    nrow = (m + 1) * n
    c = np.zeros(N)
    c[m * n:] = -(inst["theta"][:, None] * inst["w"]).ravel()  # minimize -obj
    row_ub = np.concatenate([np.zeros(m * n), np.ones(n)])
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", threads)
    for k, v in (options or {}).items():
        h.setOptionValue(k, v)
    lp = highspy.HighsLp()
    lp.num_col_ = N
    lp.num_row_ = nrow
    lp.col_cost_ = c
    lp.col_lower_ = np.zeros(N)
    lp.col_upper_ = np.ones(N)
    lp.row_lower_ = np.full(nrow, -highspy.kHighsInf)
    lp.row_upper_ = row_ub
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = start
    lp.a_matrix_.index_ = index
    lp.a_matrix_.value_ = value
    nnz_total = len(index)
    h.passModel(lp)
    del lp, start, index, value
    h.run()
    status = h.modelStatusToString(h.getModelStatus())
    sol = np.array(h.getSolution().col_value)
    Xb = np.clip(sol[: m * n].reshape(m, n), 0, 1)
    Cb = np.clip(sol[m * n:].reshape(m, n), 0, 1)
    obj = -h.getInfo().objective_function_value
    del h
    return Xb, Cb, obj, status, int(nnz_total), time.perf_counter() - t0


def lpr_mono(inst, A, rng, threads=1, options=None):
    """Algorithm 2. Returns dict with allocation (owner per point, -1 = none
    / burned), rho, LP values, t_lp (LP build+solve) and t_post (rounding,
    E[C_i], burning)."""
    lp = solve_lp(inst, A, threads, options)
    return lpr_mono_post(inst, A, rng, lp)


def lpr_mono_post(inst, A, rng, lp):
    """Steps 2-5 of Algorithm 2 given an LP result tuple from solve_lp."""
    m, n = inst["m"], inst["n"]
    Xb, Cb, lp_obj, status, nnz, t_lp = lp
    t0 = time.perf_counter()
    # Step 2-3: independent rounding, point j -> buyer i w.p. Xbar_ij
    s = Xb.sum(0)
    Xn = Xb / np.maximum(s, 1.0)  # guard tiny solver overshoot of sum<=1
    cum = np.cumsum(Xn, axis=0)
    u = rng.random(n)
    owner = (u[None, :] >= cum).sum(0)  # m means "nobody"
    owner = np.where(owner >= m, -1, owner)
    # Step 4: Cbar_i, E[C_i] via Lemma 3.5, eq. (4); rho_i
    Cbar_i = (inst["w"] * Cb).sum(1)
    with np.errstate(divide="ignore"):
        logq = np.log1p(-np.minimum(Xn, 1.0))  # log(1 - Xbar_ij')
    ECi = np.zeros(m)
    for i in range(m):
        lp_ = A[i] @ np.maximum(logq[i], -745.0)
        ECi[i] = (inst["w"][i] * (1.0 - np.exp(lp_))).sum()
    rho = np.where(ECi > 0, (1 - 1 / np.e) * Cbar_i / np.where(ECi > 0, ECi, 1), 0.0)
    rho = np.clip(rho, 0, 1)
    # Step 5: data burning
    keep = rng.random(m) < rho
    final = owner.copy()
    for i in range(m):
        if not keep[i]:
            final[owner == i] = -1
    t_post = time.perf_counter() - t0
    return dict(owner_rounded=owner, owner_final=final, rho=rho, keep=keep,
                Cbar_i=Cbar_i, ECi=ECi, lp_obj=lp_obj, lp_status=status, lp_nnz=nnz,
                t_lp=t_lp, t_post=t_post)


# ---------------------------------------------------------------- GREEDY
def greedy(inst, A_csc):
    """Item-order greedy (paper Example 1; Lehmann-Lehmann-Nisan): visit
    points in database order; give point j' to the buyer with the largest
    marginal gain theta_i * sum_{j uncovered, j' in N_i(j)} w_ij; update
    coverage.  A_csc[i] column j' lists the points j' covers for buyer i.
    ASSUMPTION: ties -> lowest buyer index; a point with zero gain for all
    buyers is still given to buyer 0 (argmax), it does not change welfare."""
    m, n = inst["m"], inst["n"]
    theta, w = inst["theta"], inst["w"]
    covered = np.zeros((m, n), dtype=bool)
    owner = np.empty(n, dtype=np.int64)
    ptr = [a.indptr for a in A_csc]
    ind = [a.indices for a in A_csc]
    gains = np.empty(m)
    for jp in range(n):
        for i in range(m):
            cols = ind[i][ptr[i][jp]:ptr[i][jp + 1]]
            unc = cols[~covered[i, cols]]
            gains[i] = theta[i] * w[i, unc].sum()
        b = int(np.argmax(gains))
        owner[jp] = b
        cols = ind[b][ptr[b][jp]:ptr[b][jp + 1]]
        covered[b, cols] = True
    return owner


def greedy_naive(inst):
    """Same item-order greedy, but computing distances on the fly (no
    precomputed neighbour structure): for each point j', one distance
    vector d(x_j', x_.) of length n, then the same gain computation.
    O(n^2 d) total.  This is a plausible 'direct' implementation."""
    m, n = inst["m"], inst["n"]
    X = inst["X"].astype(np.float64)
    sq = (X * X).sum(1)
    theta, w, r2 = inst["theta"], inst["w"], inst["radius"] ** 2
    covered = np.zeros((m, n), dtype=bool)
    owner = np.empty(n, dtype=np.int64)
    gains = np.empty(m)
    for jp in range(n):
        d2 = sq + sq[jp] - 2.0 * (X @ X[jp])
        d2[jp] = 0.0
        hit = d2[None, :] <= r2            # (m, n): j' covers j for buyer i
        newly = hit & ~covered
        gains[:] = theta * (w * newly).sum(1)
        b = int(np.argmax(gains))
        owner[jp] = b
        covered[b] |= hit[b]
    return owner


def greedy_blocked(inst, block=512):
    """Same item-order greedy, end to end (distances included) with O(block*n)
    memory: before processing points [s, e) it computes their distance rows to
    all n points with one matrix product (BLAS), thresholds them per buyer,
    then runs the sequential greedy over that block.  Needs no precomputed
    neighbour structure, so it runs on instances whose neighbour lists do not
    fit in RAM.  Note the radius belongs to the covered point j: j' covers j
    for buyer i iff d(j, j') <= r_ij."""
    m, n = inst["m"], inst["n"]
    X = np.asarray(inst["X"], dtype=np.float64)
    sq = (X * X).sum(1)
    theta, w, r2 = inst["theta"], inst["w"], inst["radius"] ** 2
    covered = np.zeros((m, n), dtype=bool)
    owner = np.empty(n, dtype=np.int64)
    gains = np.empty(m)
    for s in range(0, n, block):
        e = min(n, s + block)
        D2 = sq[s:e, None] + sq[None, :] - 2.0 * (X[s:e] @ X.T)   # (b, n): rows j'
        D2[np.arange(e - s), np.arange(s, e)] = 0.0
        hits = [[np.flatnonzero(D2[t] <= r2[i]) for i in range(m)] for t in range(e - s)]
        del D2
        for t in range(e - s):
            h = hits[t]
            for i in range(m):
                c = h[i]
                gains[i] = theta[i] * w[i, c[~covered[i, c]]].sum()
            b = int(np.argmax(gains))
            owner[s + t] = b
            covered[b, h[b]] = True
    return owner


def coverage(inst, A, owner):
    """C_i(D_i) for each buyer given owner vector (-1 = unallocated)."""
    m, n = inst["m"], inst["n"]
    C = np.zeros(m)
    for i in range(m):
        x = (owner == i).astype(np.float64)
        cov = (A[i] @ x) > 0
        C[i] = inst["w"][i][cov].sum()
    return C
