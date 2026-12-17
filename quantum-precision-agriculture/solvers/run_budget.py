#!/usr/bin/env python3
"""
run_budget.py - exact Pareto hits versus evaluation budget for PAD-SQA, MOEA/D and MOEA/D with the same block merge.

  python run_budget.py            # 10 seeds on the sub-farm, 5 on the full farm (about 3-4 minutes)

Writes pad_budget.json, pad_budget_table.tex and, if matplotlib is installed, fig_pad_budget.pdf / .png.
The budget is varied through the number of SQA sweeps and Trotter slices (PAD-SQA) and generations (MOEA/D).
"""
import json
from pathlib import Path
import numpy as np
from farm_model import subfarm, full_farm, exact_front, hits, hv
from pad_sqa import pad_sqa, moead, moead_merge, random_pad

HERE = Path(__file__).parent
SQA_LEVELS = [dict(P=1, sweeps=2, warm_sweeps=1), dict(P=2, sweeps=4, warm_sweeps=2), dict(P=4, sweeps=6, warm_sweeps=3),
              dict(P=4, sweeps=8, warm_sweeps=4), dict(P=8, sweeps=12, warm_sweeps=6)]
MOEAD_G = [10, 25, 50, 100, 200, 400]
MERGE_G = [5, 10, 25, 50, 100, 200]


def curve(fn, levels, seeds, PF):
    out = []
    for lv in levels:
        rs = [fn(lv, s) for s in seeds]
        h = [hits(r["F"], PF) for r in rs]
        out.append(dict(level=lv, evals=float(np.mean([r["evals"] for r in rs])), hits=float(np.mean(h)),
                        hits_min=int(min(h)), hv=float(np.mean([hv(r["F"]) for r in rs]))))
        print(f"    {str(lv):45s} evals {out[-1]['evals']:9.0f}  hits {out[-1]['hits']:6.1f} (min {out[-1]['hits_min']})")
    return out


def main():
    res = {}
    for name, farm, seeds in (("subfarm", subfarm(), range(10)), ("fullfarm", full_farm(), range(5))):
        _, PF = exact_front(farm); print(f"\n{name}: exact front {len(PF)} points")
        r = {}
        print("  PAD-SQA"); r["PAD-SQA"] = curve(lambda lv, s: pad_sqa(farm, seed=s, **lv), SQA_LEVELS, seeds, PF)
        print("  PAD-SQA archive only (no polish)")
        r["SQA archive only"] = curve(lambda lv, s: pad_sqa(farm, seed=s, polish=False, **lv), SQA_LEVELS, seeds, PF)
        rb = lambda lv, s: pad_sqa(farm, seed=s, polish=False, **lv)["block_evals"]
        print("  Random archive only (equal budget)")
        r["Random archive only"] = curve(lambda lv, s: random_pad(farm, rb(lv, s), seed=s, polish=False), SQA_LEVELS, seeds, PF)
        print("  Random + block polish (equal budget)")
        r["Random + block polish"] = curve(lambda lv, s: random_pad(farm, rb(lv, s), seed=s), SQA_LEVELS, seeds, PF)
        print("  MOEA/D"); r["MOEA/D"] = curve(lambda g, s: moead(farm, seed=s, G=g), MOEAD_G, seeds, PF)
        if len(farm.blocks) > 1:
            print("  MOEA/D + block merge")
            r["MOEA/D + block merge"] = curve(lambda g, s: moead_merge(farm, seed=s, G=g), MERGE_G, seeds, PF)
        res[name] = dict(front=len(PF), curves=r)
    json.dump(res, open(HERE / "pad_budget.json", "w"), indent=1)

    # smallest mean budget at which each method recovers the complete front in every seed
    lines = []
    for name, d in res.items():
        for m, c in d["curves"].items():
            full = [p["evals"] for p in c if p["hits_min"] == d["front"]]
            lines.append(f"{'Sub-farm' if name == 'subfarm' else 'Complete farm'} & {m} & "
                         f"{max(p['hits'] for p in c):.1f} & " + (f"{min(full):,.0f}" if full else "not reached") + " \\\\")
    open(HERE / "pad_budget_table.tex", "w").write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))

    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: figure skipped"); return
    style = {"PAD-SQA": ("#1b6ca8", "o", "-"), "SQA archive only": ("#5dade2", "o", "--"),
             "Random archive only": ("#b9770e", "x", ":"), "Random + block polish": ("#b9770e", "d", "-."),
             "MOEA/D": ("#c0392b", "s", "-"), "MOEA/D + block merge": ("#7f8c8d", "^", "--")}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, (name, d) in zip(axes, res.items()):
        for m, c in d["curves"].items():
            col, mk, ls = style[m]
            ax.plot([p["evals"] for p in c], [p["hits"] for p in c], ls, marker=mk, color=col, label=m, ms=5, lw=1.5)
        ax.axhline(d["front"], color="black", lw=0.8, ls=":")
        ax.set_xscale("log"); ax.set_xlabel("Evaluations (log scale)"); ax.set_ylabel(f"Exact Pareto points (of {d['front']})")
        ax.set_title("(a) 16-qubit sub-farm" if name == "subfarm" else "(b) Complete six-zone farm", fontsize=10)
        ax.grid(alpha=0.3); ax.set_ylim(0, d["front"] * 1.05)
    axes[1].legend(fontsize=7.5, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.tight_layout(); fig.savefig(HERE / "fig_pad_budget.pdf"); fig.savefig(HERE / "fig_pad_budget.png", dpi=200)
    print("wrote fig_pad_budget.pdf / .png")


if __name__ == "__main__":
    main()
