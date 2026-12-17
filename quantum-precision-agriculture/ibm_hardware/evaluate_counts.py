#!/usr/bin/env python3
"""
evaluate_counts.py - score hardware (or emulator) measurement counts exactly like the simulations in the paper.

  python evaluate_counts.py counts_ibm_kingston.json [--no-mitigation]

For each circuit family it reports: mean approximation ratio r and success probability P_opt (from the measured
distribution), best-of-shots hypervolume / IGD / exact Pareto hits (one point per weight vector), and the number of
exact Pareto points in the sample archive (all measured bitstrings). Readout errors are mitigated with a tensored
per-qubit model estimated from the two calibration circuits (all-|0>, all-|1>). Writes <counts>_scores.json and a
LaTeX table body <counts>_table.tex, and prints the simulated hardware-realistic prediction for comparison.
"""
import argparse, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).parent
REF = np.array([1.1, 1.1, 1.1]); MC = np.random.default_rng(12345).uniform(0, 1.1, size=(400_000, 3))


def nondominated(F):
    F = np.round(np.asarray(F, float), 9); order = np.lexsort(F.T[::-1]); keep = np.zeros(len(F), bool); front = np.empty((0, 3))
    for i in order:
        p = F[i]
        if len(front) and (np.any(np.all(front <= p, 1) & np.any(front < p, 1)) or np.any(np.all(front == p, 1))):
            continue
        keep[i] = True; front = np.vstack([front, p])
    return keep


def hv(P):
    P = np.unique(np.round(P, 9), axis=0); P = P[nondominated(P)]; dom = np.zeros(len(MC), bool)
    for p in P:
        dom |= np.all(MC >= p, 1)
    return dom.mean() * np.prod(REF)


def igd(A, R):
    return np.linalg.norm(R[:, None] - A[None], axis=2).min(1).mean()


def hits(A, R):
    return int(sum(np.any(np.all(np.abs(A - r) < 1e-9, 1)) for r in R))


def to_probs(counts, n):
    p = np.zeros(2 ** n)
    for key, c in counts.items():
        p[int(key.replace(" ", ""), 2)] += c
    return p / p.sum()


def readout_model(cal, n):
    """Per-qubit P(1|0) and P(0|1) from the all-0 and all-1 calibration circuits."""
    p0 = to_probs(cal[0], n); p1 = to_probs(cal[1], n); idx = np.arange(2 ** n)
    e01 = np.array([p0[((idx >> q) & 1) == 1].sum() for q in range(n)])
    e10 = np.array([p1[((idx >> q) & 1) == 0].sum() for q in range(n)])
    return e01, e10


def unfold(P, e01, e10, n):
    P = P.copy()
    for q in range(n):
        M = np.linalg.inv(np.array([[1 - e01[q], e10[q]], [e01[q], 1 - e10[q]]]))
        v = P.reshape(-1, 2, 2 ** q); a, b = v[:, 0, :].copy(), v[:, 1, :].copy()
        v[:, 0, :] = M[0, 0] * a + M[0, 1] * b; v[:, 1, :] = M[1, 0] * a + M[1, 1] * b
    P = np.clip(P, 0, None); return P / P.sum()


def score(data, job, obj, mitigate=True):
    n = job["n"]; Fn = obj["Fn"]; PF = obj["PF"]; W = [np.array(w["weight"]) for w in job["weights"]]
    res = data["results"]
    cal = {r["k"]: r["counts"] for r in res if r["variant"] == "readout_calibration"}
    e01 = e10 = None
    if mitigate and len(cal) == 2:
        e01, e10 = readout_model(cal, n)
    out = {"readout": None if e01 is None else dict(e01_median=float(np.median(e01)), e10_median=float(np.median(e10)))}
    for v in sorted(set(r["variant"] for r in res) - {"readout_calibration"}):
        rs = sorted([r for r in res if r["variant"] == v], key=lambda r: r["k"])
        ar, po, best, arch, tq = [], [], [], [], []
        for r in rs:
            C = Fn @ W[r["k"]]; P = to_probs(r["counts"], n)
            Pm = unfold(P, e01, e10, n) if e01 is not None else P
            ar.append((C.max() - Pm @ C) / (C.max() - C.min())); po.append(Pm[np.isclose(C, C.min())].sum())
            seen = np.nonzero(P)[0]                                   # raw samples define the archive / best read-out
            best.append(seen[C[seen].argmin()]); arch += seen.tolist(); tq.append(r.get("two_qubit_gates", 0))
        A = Fn[np.array(best)]; Ar = Fn[np.array(sorted(set(arch)))]
        out[v] = dict(weights=len(rs), AR=float(np.mean(ar)), Popt=float(np.mean(po)), HV=float(hv(A)),
                      IGD=float(igd(np.unique(np.round(A, 9), axis=0), PF)), hits=hits(A, PF), archive_hits=hits(Ar, PF),
                      two_qubit_gates_mean=float(np.mean(tq)))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("counts"); ap.add_argument("--no-mitigation", action="store_true")
    ap.add_argument("--job", default=str(HERE / "job_epoch15.json")); ap.add_argument("--objectives", default=str(HERE / "objectives_epoch15.npz"))
    a = ap.parse_args()
    data = json.load(open(a.counts)); job = json.load(open(a.job)); obj = dict(np.load(a.objectives))
    s = score(data, job, obj, not a.no_mitigation)
    stem = Path(a.counts).with_suffix("")
    json.dump(s, open(f"{stem}_scores.json", "w"), indent=1)
    rows = [f"{v} & {m['two_qubit_gates_mean']:.0f} & {m['AR']:.3f} & {m['Popt']:.3f} & {m['HV']:.3f} & {m['IGD']:.4f} & {m['hits']} & {m['archive_hits']} \\\\"
            for v, m in s.items() if v != "readout"]
    open(f"{stem}_table.tex", "w").write("\n".join(rows) + "\n")
    print(f"backend {data.get('backend')} ({data.get('mode')}), {data.get('shots')} shots; readout {s['readout']}")
    print(f"{'circuit':18s} {'2q':>5s} {'r':>6s} {'Popt':>6s} {'HV':>6s} {'hits':>5s} {'archive':>8s}   (exact front: {len(obj['PF'])} points)")
    for v, m in s.items():
        if v != "readout":
            print(f"{v:18s} {m['two_qubit_gates_mean']:5.0f} {m['AR']:6.3f} {m['Popt']:6.3f} {m['HV']:6.3f} {m['hits']:5d} {m['archive_hits']:8d}")
    pred = HERE / "simulated_prediction.json"
    if pred.exists():
        P = json.load(open(pred))
        print("\nsimulated prediction (full hardware-realistic model, Heron medians):")
        for v, m in P.items():
            print(f"{v:18s}       {m['AR']:6.3f} {m['Popt']:6.3f} {m['HV']:6.3f} {m['hits']:5.1f} {m['archive_hits']:8.1f}")


if __name__ == "__main__":
    main()
