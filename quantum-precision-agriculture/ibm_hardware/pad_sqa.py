"""pad_sqa.py - Pareto-Archived Decomposed Simulated Quantum Annealing (PAD-SQA), plus the MOEA/D baseline.

PAD-SQA has four steps:
  1. Decompose: zones whose coupling K exceeds a threshold form one block (at most 4 zones = 16 qubits).
     The paper's layout gives {Farm1-A, Farm1-B} (8 qubits) and the Lang cluster (16 qubits), K = 0 between them.
  2. Sample each block with path-integral SQA on the augmented Tchebycheff cost of each of the 105 weight
     vectors (H = 13, the MOEA/D lattice), keeping EVERY replica state at every sweep in the block archive.
     A second, short reverse-annealing pass restarts each weight from its neighbours' best states.
  3. Merge: objectives are additive over uncoupled blocks, so every Pareto-optimal farm allocation is made of
     Pareto-optimal block allocations; the farm front is ND(A_1 (+) A_2), with no new objective evaluations.
  4. Polish: Pareto local search (single-gene moves) inside each block before the merge, which completes the
     block fronts cheaply. For coupled blocks the same routine can be run on the merged farm front.

The block sampler can be replaced by measured QAOA / VQE counts (e.g. counts_ibm_fez.json), which turns PAD-SQA
into the quantum-assisted PAD-QAOA: the IBM Fez archive covers the Lang block, SQA covers Farm1.

Evaluation accounting: one SQA flip proposal updates three objective deltas in O(n), so we report proposals and,
for comparison with MOEA/D's full evaluations, full-evaluation equivalents = proposals / n. Wall-clock time is
reported as well; it is the most neutral measure.
"""
import time
import numpy as np
from farm_model import Farm, nd_mask, simplex


# ------------------------------------------------------------------------------------------------ QUBO of a block
def block_qubo(block, U):
    """Exact QUBO coefficients of the three normalized block objectives: f_k(x) = c_k + h_k.x + x.J_k.x (J upper, sym)."""
    n = block.n; e = 1 << np.arange(n, dtype=np.int64)
    f0 = block.raw([0])[0] / U
    fi = block.raw(e) / U
    pair = np.array([e[i] | e[j] for i in range(n) for j in range(i + 1, n)], dtype=np.int64)
    fij = block.raw(pair) / U
    h = (fi - f0).T                                                  # (3, n)
    J = np.zeros((3, n, n)); t = 0
    for i in range(n):
        for j in range(i + 1, n):
            v = fij[t] - fi[i] - fi[j] + f0; J[:, i, j] = J[:, j, i] = v; t += 1
    return f0, h, J                                                  # J symmetric, zero diagonal


# ------------------------------------------------------------------------------------- Tchebycheff SQA (vectorized)
def tcheb(F, lam, z, rho):
    """Augmented Tchebycheff cost; F (..., 3), lam (..., 3)."""
    return np.max(lam * (F - z), -1) + rho * np.sum(lam * F, -1)


def sqa_block(block, U, weights, rng, P=4, sweeps=8, gamma=(1.5, 1e-3), T=2e-3, rho=1e-3,
              warm_sweeps=4, warm_gamma=0.3, neighbours=10):
    """Path-integral SQA for all weight vectors at once. Returns (archive indices, flip proposals)."""
    n = block.n; f0, h, J = block_qubo(block, U)
    Wn = len(weights); lam = np.where(weights == 0, 1e-6, weights)
    pw = (1 << np.arange(n, dtype=np.int64))
    z = np.full(3, -1e-3)                                            # objectives are >= 0: z below the ideal point
    seen = []; props = 0
    B = np.argsort(np.linalg.norm(weights[:, None] - weights[None], axis=2), 1)[:, :neighbours]

    def run(x, n_sweeps, g0, g1):
        nonlocal props
        F = f0 + x @ h.T + np.einsum("wpi,kij,wpj->wpk", x, J, x) / 2         # (Wn, P, 3)
        Lf = h[None, None] + np.einsum("kij,wpj->wpki", J, x)                 # local fields (Wn, P, 3, n)
        lw = lam[:, None, :]
        for s in range(n_sweeps):
            g = g0 * (g1 / g0) ** (s / max(n_sweeps - 1, 1))
            Jp = -0.5 * P * T * np.log(np.tanh(g / (P * T)))                  # inter-slice coupling
            for par in (0, 1):
                sl = np.arange(par, P, 2)
                for i in rng.permutation(n):
                    xs = x[:, sl, i]; sgn = 1 - 2 * xs                          # +1 flips 0->1
                    Fs = F[:, sl]; Fn = Fs + sgn[..., None] * Lf[:, sl][..., i]
                    dE = (tcheb(Fn, lw, z, rho) - tcheb(Fs, lw, z, rho)) / P
                    sp = 2 * x[:, (sl - 1) % P, i] - 1; sn = 2 * x[:, (sl + 1) % P, i] - 1; sc = 2 * xs - 1
                    dH = dE + 2 * Jp * sc * (sp + sn) / P
                    acc = rng.random(dH.shape) < np.exp(-np.clip(dH / T, 0, 50))
                    props += acc.size
                    if acc.any():
                        wi, si = np.nonzero(acc); ss = sl[si]
                        d = sgn[wi, si]
                        F[wi, ss] += d[:, None] * Lf[wi, ss, :, i]
                        Lf[wi, ss] += d[:, None, None] * J[None, :, :, i]
                        x[wi, ss, i] ^= 1
            seen.append((x @ pw).ravel())
        return x, F

    x = rng.integers(0, 2, size=(Wn, P, n)).astype(np.int64)
    x, F = run(x, sweeps, *gamma)
    if warm_sweeps:                                                          # neighbour warm start + reverse anneal
        cost = tcheb(F, lam[:, None, :], z, rho)                            # (Wn, P)
        best = x[np.arange(Wn), cost.argmin(1)]                             # (Wn, n)
        pick = B[np.arange(Wn)[:, None], rng.integers(0, neighbours, size=(Wn, P))]
        x = best[pick].copy()
        run(x, warm_sweeps, warm_gamma, gamma[1])
    arch = np.unique(np.concatenate(seen))
    return arch, props


# ---------------------------------------------------------------------------------------------- merge and polish
def block_front(block, U, idx):
    idx = np.unique(np.asarray(idx, dtype=np.int64)); F = block.raw(idx) / U; m = nd_mask(F)
    return idx[m], F[m]


def merge(farm, fronts):
    """ND of the Minkowski sum of block fronts (exact for uncoupled, additive blocks)."""
    idx = np.zeros(1, dtype=np.int64); F = np.zeros((1, 3)); shift = 0
    for b, (bi, bF) in zip(farm.blocks, fronts):
        idx = (idx[:, None] | (bi[None] << shift)).ravel(); F = (F[:, None] + bF[None]).reshape(-1, 3); shift += b.n
    m = nd_mask(F)
    return idx[m], F[m]


def gene_neighbours(idx, n):
    """All allocations that differ in one gene (one zone's irrigation or fertilizer level)."""
    out = []
    for g in range(n // 2):                                   # gene g = bits 2g, 2g+1
        mask = np.int64(3) << (2 * g)
        for lv in range(4):
            out.append((idx & ~mask) | (np.int64(lv) << (2 * g)))
    out = np.unique(np.concatenate(out)); return out[~np.isin(out, idx)]


def pareto_local_search(evaluate, n, idx, F, max_rounds=20):
    """Pareto local search with single-gene moves. evaluate(idx) -> objective vectors; n = number of bits."""
    evals = 0; done = set()
    for _ in range(max_rounds):
        todo = idx[~np.isin(idx, list(done))] if done else idx          # expand only points not yet expanded
        if not len(todo):
            break
        cand = gene_neighbours(todo, n); cand = cand[~np.isin(cand, idx)]
        done.update(todo.tolist())
        if not len(cand):
            break
        Fc = evaluate(cand); evals += len(cand)
        A = np.concatenate([idx, cand]); FA = np.vstack([F, Fc]); m = nd_mask(FA)
        new = A[m]
        if set(new.tolist()) == set(idx.tolist()):
            break
        idx, F = new, FA[m]
    return idx, F, evals


def pad_sqa(farm, seed=0, H=13, polish=True, block_samples=None, **sqa_kw):
    """PAD-SQA. polish=True runs Pareto local search inside each block before the merge (cheap, and exact for
    uncoupled blocks). block_samples: optional {block number: allocation indices} from hardware counts; those blocks
    skip SQA (PAD-QAOA)."""
    rng = np.random.default_rng(seed); t = time.perf_counter(); W = simplex(H)
    fronts, props, equiv, pls, block_evals = [], 0, 0.0, 0, []
    for bnum, b in enumerate(farm.blocks):
        e0 = equiv
        if block_samples and bnum in block_samples:
            arch = block_samples[bnum]
        else:
            arch, p = sqa_block(b, farm.U, W, rng, **sqa_kw); props += p; equiv += p / b.n
        equiv += len(arch)                                  # each archived state is scored once
        block_evals.append(equiv - e0)
        bi, bF = block_front(b, farm.U, arch)
        if polish:
            bi, bF, e = pareto_local_search(lambda i, b=b: b.raw(i) / farm.U, b.n, bi, bF); pls += e
        fronts.append((bi, bF))
    idx, F = merge(farm, fronts)
    return dict(idx=idx, F=F, proposals=props, evals=equiv + pls, pls_evals=pls, time=time.perf_counter() - t,
                block_front_sizes=[len(f[0]) for f in fronts], block_evals=block_evals)


def random_pad(farm, budgets, seed=0, polish=True):
    """Control: the PAD pipeline with uniform random bitstrings in place of the SQA archive.
    budgets[b] = number of random draws for block b (set it to PAD-SQA's pre-polish evaluations for that block)."""
    rng = np.random.default_rng(seed); t = time.perf_counter(); fronts, evals = [], 0
    for b, k in zip(farm.blocks, budgets):
        arch = np.unique(rng.integers(0, 1 << b.n, int(k))); evals += len(arch)
        bi, bF = block_front(b, farm.U, arch)
        if polish:
            bi, bF, e = pareto_local_search(lambda i, b=b: b.raw(i) / farm.U, b.n, bi, bF); evals += e
        fronts.append((bi, bF))
    idx, F = merge(farm, fronts)
    return dict(idx=idx, F=F, evals=evals, time=time.perf_counter() - t)


def counts_to_indices(path, variants=None):
    """All measured bitstrings of a run_ibm.py counts file as allocation indices (qubit q = bit q)."""
    import json
    data = json.load(open(path)); out = set()
    for r in data["results"]:
        if r["variant"] == "readout_calibration" or (variants and r["variant"] not in variants):
            continue
        out.update(int(k.replace(" ", ""), 2) for k in r["counts"])
    return np.array(sorted(out), dtype=np.int64)


def moead_merge(farm, seed=0, **kw):
    """Ablation: the same decomposition and merge as PAD-SQA, with MOEA/D as the block solver instead of SQA.
    Dominance inside a block does not depend on the per-objective normalization, so each block runs on its own."""
    t = time.perf_counter(); fronts = []; evals = 0
    for bnum, b in enumerate(farm.blocks):
        r = moead(Farm([b]), seed=seed + 1000 * bnum, **kw); evals += r["evals"]
        fronts.append(block_front(b, farm.U, r["idx"]))
    idx, F = merge(farm, fronts)
    return dict(idx=idx, F=F, evals=evals, time=time.perf_counter() - t)


# ---------------------------------------------------------------------------------------- MOEA/D (paper settings)
def moead(farm, seed=0, H=13, T=10, G=200, pc=0.9):
    """MOEA/D with Tchebycheff decomposition, as in Section 3.9.6: N = 105, T = 10, G = 200, uniform crossover,
    random-reset mutation 1/n per gene, replace every neighbour not worsened, external archive."""
    rng = np.random.default_rng(seed); t = time.perf_counter()
    Z = farm.n // 4; ng = 2 * Z; lam = simplex(H); lam = np.where(lam == 0, 1e-6, lam); N = len(lam)
    B = np.argsort(np.linalg.norm(lam[:, None] - lam[None], axis=2), 1)[:, :T]
    # genome (omega_1..omega_Z, phi_1..phi_Z) <-> allocation index
    shift_w = 4 * np.arange(Z); shift_f = 4 * np.arange(Z) + 2

    def to_idx(g):
        g = np.atleast_2d(g).astype(np.int64)
        return (g[:, :Z] << shift_w).sum(1) + (g[:, Z:] << shift_f).sum(1)
    pop = rng.integers(0, 4, size=(N, ng)); Fp = farm.evaluate(to_idx(pop)); evals = N
    zid = Fp.min(0)
    archI = to_idx(pop); archF = Fp.copy(); m = nd_mask(archF); archI, archF = archI[m], archF[m]
    for _ in range(G):
        for j in range(N):
            k, l = rng.choice(B[j], 2, replace=False)
            y = pop[k].copy()
            if rng.random() < pc:
                sw = rng.random(ng) < 0.5; y[sw] = pop[l][sw]
            mu = rng.random(ng) < 1.0 / ng; y[mu] = rng.integers(0, 4, mu.sum())
            yi = to_idx(y); Fy = farm.evaluate(yi)[0]; evals += 1
            zid = np.minimum(zid, Fy)
            gy = np.max(lam[B[j]] * np.abs(Fy - zid), 1); gi = np.max(lam[B[j]] * np.abs(Fp[B[j]] - zid), 1)
            rep = B[j][gy <= gi]; pop[rep] = y; Fp[rep] = Fy
            # external archive
            if not np.any(np.all(archF <= Fy + 1e-12, 1)):
                keep = ~np.all(Fy <= archF + 1e-12, 1); archI = np.append(archI[keep], yi); archF = np.vstack([archF[keep], Fy])
    return dict(idx=archI, F=archF, evals=evals, time=time.perf_counter() - t)
