#!/usr/bin/env python3
"""
run_pad.py - compare PAD-SQA (and the quantum-assisted PAD-QAOA) with MOEA/D on the paper's two instances.

  python run_pad.py                                   # 10 seeds on the sub-farm, 5 on the full farm (paper protocol)
  python run_pad.py --counts counts_ibm_fez.json      # also PAD-QAOA: Lang block sampled by the IBM Fez circuits
  python run_pad.py --check                           # also brute-force check of the full-farm front (about 2-3 minutes)

Writes pad_results.json and the LaTeX table bodies pad_table_subfarm.tex and pad_table_fullfarm.tex.
Evaluations: full objective evaluations for MOEA/D; for PAD-SQA, SQA flip proposals / n plus one evaluation per archived
state plus Pareto-local-search evaluations (see pad_sqa.py).
"""
import argparse, json
from pathlib import Path
import numpy as np
from farm_model import subfarm, full_farm, exact_front, hv, igd, hits
from pad_sqa import pad_sqa, moead, moead_merge, random_pad, counts_to_indices

HERE = Path(__file__).parent


def score(r, PF):
    F = np.unique(np.round(r["F"], 12), axis=0)
    return dict(HV=hv(F), IGD=igd(F, PF), hits=hits(F, PF), size=len(F), evals=float(r["evals"]), time=r["time"])


def summarize(rows):
    out = {}
    for k in rows[0]:
        v = np.array([r[k] for r in rows], float); out[k] = (float(v.mean()), float(v.std()))
    return out


def run(farm, PF, seeds, methods):
    res = {}
    for name, fn in methods.items():
        rows = [score(fn(s), PF) for s in seeds]
        res[name] = summarize(rows)
        m = res[name]
        print(f"  {name:50s} HV {m['HV'][0]:.3f}  IGD {m['IGD'][0]:.5f}  hits {m['hits'][0]:6.1f} (min {min(r['hits'] for r in rows)})"
              f"  |P| {m['size'][0]:6.1f}  evals {m['evals'][0]:9.0f}  time {m['time'][0]:6.2f} s")
    return res


def tex(res, PF):
    lines = []
    for name, m in res.items():
        lines.append(f"{name} & {m['HV'][0]:.3f} $\\pm$ {m['HV'][1]:.3f} & {m['IGD'][0]:.5f} & {m['hits'][0]:.1f} & "
                     f"{m['size'][0]:.1f} & {m['time'][0]:.2f} & {m['evals'][0]:,.0f} \\\\")
    lines.append(f"Exact Pareto front & {hv(PF):.3f} & 0.00000 & {len(PF)} & {len(PF)} & -- & -- \\\\")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds-sub", type=int, default=10); ap.add_argument("--seeds-full", type=int, default=5)
    ap.add_argument("--counts", default=None, help="run_ibm.py counts file for PAD-QAOA (e.g. counts_ibm_fez.json)")
    ap.add_argument("--check", action="store_true", help="brute-force check of the exact full-farm front")
    a = ap.parse_args()

    sf, ff = subfarm(), full_farm()
    _, PFs = exact_front(sf); _, PFf = exact_front(ff)
    print(f"exact fronts: sub-farm {len(PFs)} points (HV {hv(PFs):.3f}); full farm {len(PFf)} points (HV {hv(PFf):.3f})")
    if a.check:
        A, B = ff.blocks; RA, RB = A.raw(), B.raw(); bad = unc = 0
        for i in range(len(RA)):
            X = (RA[i] + RB) / ff.U
            bad += np.sum(np.all(X[:, None] <= PFf[None] + 1e-12, 2) & np.any(X[:, None] < PFf[None] - 1e-12, 2))
            unc += np.sum(~np.any(np.all(PFf[None] <= X[:, None] + 1e-12, 2), 1))
        print(f"brute force over {len(RA) * len(RB):,} allocations: {bad} dominate a front point, {unc} not covered")

    ibm = counts_to_indices(a.counts) if a.counts else None
    out = {}
    print(f"\n16-qubit sub-farm, {a.seeds_sub} seeds")
    def rand_ctrl(farm, polish=True):   # random bitstrings, same pre-polish budget per block as PAD-SQA, same merge
        return lambda s: random_pad(farm, pad_sqa(farm, seed=s, polish=False)["block_evals"], seed=s, polish=polish)
    m_sub = {"MOEA/D": lambda s: moead(sf, seed=s),
             "Random archive (equal budget, no polish)": rand_ctrl(sf, False),
             "Random + block polish (equal budget)": rand_ctrl(sf),
             "PAD-SQA (no polish)": lambda s: pad_sqa(sf, seed=s, polish=False),
             "PAD-SQA": lambda s: pad_sqa(sf, seed=s)}
    if ibm is not None:
        m_sub["PAD-QAOA (IBM Fez archive)"] = lambda s: pad_sqa(sf, seed=s, block_samples={0: ibm})
    out["subfarm"] = run(sf, PFs, range(a.seeds_sub), m_sub)

    print(f"\nComplete six-zone farm, {a.seeds_full} seeds")
    m_full = {"MOEA/D": lambda s: moead(ff, seed=s),
              "MOEA/D + block merge (G=100 per block)": lambda s: moead_merge(ff, seed=s, G=100),
              "Random archive + merge (equal budget, no polish)": rand_ctrl(ff, False),
              "Random + block polish + merge (equal budget)": rand_ctrl(ff),
              "PAD-SQA (no polish)": lambda s: pad_sqa(ff, seed=s, polish=False),
              "PAD-SQA": lambda s: pad_sqa(ff, seed=s)}
    if ibm is not None:
        m_full["PAD-QAOA (IBM Fez, Lang block)"] = lambda s: pad_sqa(ff, seed=s, block_samples={1: ibm})
    out["fullfarm"] = run(ff, PFf, range(a.seeds_full), m_full)

    json.dump(out, open(HERE / "pad_results.json", "w"), indent=1)
    open(HERE / "pad_table_subfarm.tex", "w").write(tex(out["subfarm"], PFs))
    open(HERE / "pad_table_fullfarm.tex", "w").write(tex(out["fullfarm"], PFf))
    print("\nwrote pad_results.json, pad_table_subfarm.tex, pad_table_fullfarm.tex")


if __name__ == "__main__":
    main()
