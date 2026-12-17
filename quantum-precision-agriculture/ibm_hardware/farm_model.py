"""farm_model.py - the paper's three-objective allocation model (Eqs. 2-5) and Pareto utilities.

The four Farm2/Farm3 zones (the 16-qubit sub-farm, epoch 15) use needs and couplings recovered from
objectives_epoch15.npz: refitting Eqs. (3)-(5) to the 2^16 stored objective vectors reproduces them to 3e-12.
The two Farm1 zones use the epoch-15 needs printed in Section 4.7 of the paper (rounded to 0.1) and K = 0.61.
If you have the unrounded Farm1 estimates from run_field.py, put them in FARM1 below.

Encoding (identical to the QUBO / circuits): zone z uses bits 4z, 4z+1 (irrigation level) and 4z+2, 4z+3
(fertilizer level); w = 5 * level mm, f = 12 * level kg/ha. Bit q of an allocation index is qubit q.
"""
import numpy as np

AREA, WMAX, FMAX, ETA, KW, KF = 0.4, 15.0, 36.0, 0.3, 0.15, 0.05

# Lang cluster (Farm2-A, Farm2-B, Farm3-A, Farm3-B in qubit order), recovered from objectives_epoch15.npz
LANG = dict(
    names=["Lang-z0", "Lang-z1", "Lang-z2", "Lang-z3"],
    W=[21.479302354907, 17.046339359974, 10.819774476198, 10.371725401498],
    F=[17.101518880062, 3.689206363731, 2.206049953419, 2.371691826321],
    K={(0, 1): 0.852133837185, (0, 2): 0.099961232193, (0, 3): 0.089021807683,
       (1, 2): 0.112331156644, (1, 3): 0.100133251412, (2, 3): 0.889414303915},
)
# Farm1 (Rongla), paper Section 4.7: irrigation 13.9 / 15.6 mm, fertilizer 19.9 / 31.1 kg/ha, K = 0.61
FARM1 = dict(names=["Farm1-A", "Farm1-B"], W=[13.9, 15.6], F=[19.9, 31.1], K={(0, 1): 0.61})


def levels(Z, idx=None):
    """Irrigation (mm) and fertilizer (kg/ha) per zone for allocation indices idx (default: all 16^Z)."""
    idx = np.arange(16 ** Z) if idx is None else np.asarray(idx)
    b = (idx[:, None] >> np.arange(4 * Z)) & 1
    return 5.0 * (b[:, 0::4] + 2 * b[:, 1::4]), 12.0 * (b[:, 2::4] + 2 * b[:, 3::4])


class Block:
    """One geographic block of zones with its own coupling matrix; objectives are raw (unnormalized)."""

    def __init__(self, spec):
        self.names, self.W, self.F = spec["names"], np.array(spec["W"], float), np.array(spec["F"], float)
        self.Z = len(self.W); self.n = 4 * self.Z
        self.K = np.zeros((self.Z, self.Z))
        for (i, j), v in spec["K"].items():
            self.K[i, j] = self.K[j, i] = v

    def raw(self, idx=None):
        w, f = levels(self.Z, idx)
        we, fe = w + KW * w @ self.K, f + KF * f @ self.K
        f1 = (AREA * (((self.W - we) / WMAX) ** 2 + ((self.F - fe) / FMAX) ** 2)).sum(1)
        f2 = 10 * (AREA * w).sum(1)
        f3 = (AREA * f * (1 + ETA * w / WMAX)).sum(1)
        return np.stack([f1, f2, f3], 1)


class Farm:
    """Blocks with zero coupling between them (the paper's layout: Farm1 is 2.7 km from the Lang cluster).
    Objectives are additive over blocks and normalized by the farm-wide U_k (Section 3.4)."""

    def __init__(self, blocks):
        self.blocks = blocks; self.n = sum(b.n for b in blocks)
        lo = sum(b.raw([0])[0] for b in blocks); hi = sum(b.raw([16 ** b.Z - 1])[0] for b in blocks)
        self.U = np.maximum(lo, hi)

    def split(self, idx):
        """Full allocation index -> per-block indices (blocks are consecutive in qubit order)."""
        idx = np.asarray(idx, dtype=np.int64); out = []
        for b in self.blocks:
            out.append(idx & ((1 << b.n) - 1)); idx = idx >> b.n
        return out

    def join(self, parts):
        idx = np.zeros(len(parts[0]), dtype=np.int64); s = 0
        for b, p in zip(self.blocks, parts):
            idx |= np.asarray(p, dtype=np.int64) << s; s += b.n
        return idx

    def evaluate(self, idx):
        return sum(b.raw(p) for b, p in zip(self.blocks, self.split(idx))) / self.U


def subfarm():
    return Farm([Block(LANG)])


def full_farm():
    return Farm([Block(FARM1), Block(LANG)])


# ---------------------------------------------------------------- Pareto utilities (same conventions as evaluate_counts.py)
REF = np.array([1.1, 1.1, 1.1]); MC = np.random.default_rng(12345).uniform(0, 1.1, size=(400_000, 3))


def nd_mask(F):
    """Non-dominated mask; vectors equal to within 1e-9 count once (first kept)."""
    F = np.round(np.asarray(F, float), 9); order = np.lexsort(F.T[::-1]); keep = np.zeros(len(F), bool)
    front = np.empty((0, F.shape[1]))
    for i in order:
        p = F[i]
        if len(front) and np.any(np.all(front <= p, 1)):
            continue
        keep[i] = True; front = np.vstack([front, p])
    return keep


def hv(P):
    P = np.unique(np.round(np.asarray(P), 9), axis=0); P = P[nd_mask(P)]; dom = np.zeros(len(MC), bool)
    for p in P:
        dom |= np.all(MC >= p, 1)
    return dom.mean() * np.prod(REF)


def igd(A, R):
    return np.linalg.norm(R[:, None] - A[None], axis=2).min(1).mean()


def hits(A, R):
    return int(sum(np.any(np.all(np.abs(A - r) < 1e-9, 1)) for r in R))


def simplex(H, m=3):
    return np.array([(i / H, j / H, (H - i - j) / H) for i in range(H + 1) for j in range(H + 1 - i)])


def exact_front(farm):
    """Exact Pareto front. Because blocks are uncoupled and objectives additive, every Pareto-optimal
    allocation consists of Pareto-optimal block allocations, so the front is ND(PF_1 (+) PF_2 (+) ...)."""
    cand_idx, cand_raw = [np.zeros(1, dtype=np.int64)], np.zeros((1, 3))
    shift = 0
    for b in farm.blocks:
        R = b.raw(); m = nd_mask(R); bi = np.nonzero(m)[0]
        cand_raw = (cand_raw[:, None, :] + R[bi][None]).reshape(-1, 3)
        cand_idx = [(c[:, None] | (bi.astype(np.int64)[None] << shift)).ravel() for c in cand_idx]
        shift += b.n
    F = cand_raw / farm.U; m = nd_mask(F)
    return cand_idx[0][m], F[m]
