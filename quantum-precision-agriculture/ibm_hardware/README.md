# Running the paper's quantum circuits on IBM Quantum hardware

This folder holds the 84 trained circuits of the paper: 21 weight vectors × {QAOA p=1, 2, 3, CVaR-VQE},
for the 16-qubit Farm2/Farm3 sub-farm at epoch 15. It also holds the scripts to run them and score the results
exactly as in the paper.

| File | Purpose |
|---|---|
| `job_epoch15.json` | Ising coefficients and trained angles for every circuit (exported by `code/export_hardware_job.py`) |
| `objectives_epoch15.npz` | normalized objectives of all 2^16 allocations and the exact Pareto front (needed for scoring) |
| `circuits.py` | the gate sequences (H, RZ, RZZ, RX / RY, CZ), shared by the self-check and the Qiskit builder |
| `verification.json` | gate-by-gate check: the exported circuits reproduce the paper's state-vector distributions to 5.4e-13 |
| `run_ibm.py` | transpiles and runs the circuits on a noisy IBM emulator (`--mode fake`) or on real hardware (`--mode ibm`) |
| `evaluate_counts.py` | scores a counts file: r, P_opt, best-of-shots HV / IGD / hits, sample-archive Pareto hits; readout mitigation |
| `simulated_prediction.json` | what the hardware-realistic noise model predicts for a 4096-shot run, used for comparison |
| `farm_model.py` | the allocation model (Eqs. 2-5) for the sub-farm and the complete six-zone farm, exact fronts, HV / IGD / hits |
| `pad_sqa.py` | PAD-SQA (Pareto-archived decomposed SQA), PAD-QAOA (hardware counts as block sampler), MOEA/D baseline |
| `run_pad.py` | runs the PAD-SQA vs MOEA/D comparison and writes `pad_results.json` and two LaTeX table bodies |

## 1. Install (Python 3.10+)
```
pip install "qiskit>=1.3" "qiskit-ibm-runtime>=0.34" qiskit-aer numpy
```

## 2. Dry run on your laptop: no account and no QPU time
```
python run_ibm.py --mode fake --variants p1 vqe --weights 0 12 20 --shots 1024
python evaluate_counts.py counts_fake_fez.json
```
This uses a noisy emulator of an IBM Heron device (FakeFez, or the first available fake backend). Run this first:
`run_ibm.py` was written without access to Qiskit, so this is where any API mismatch with your installed version will show up.

## 3. Real hardware
1. Create a free account at quantum.cloud.ibm.com and copy your API key. Save it once:
   ```python
   from qiskit_ibm_runtime import QiskitRuntimeService
   QiskitRuntimeService.save_account(channel="ibm_quantum_platform", token="YOUR_API_KEY", set_as_default=True)
   ```
2. Check the cost first; this only transpiles and prints gate counts and a QPU-time estimate:
   ```
   python run_ibm.py --mode ibm --estimate
   ```
3. Run. All 84 circuits plus 2 readout-calibration circuits at 4096 shots take roughly 2 minutes of QPU time,
   within the Open Plan's 10 minutes per 28 days:
   ```
   python run_ibm.py --mode ibm --shots 4096                 # least busy device
   python run_ibm.py --mode ibm --backend ibm_kingston       # or a named device
   ```
   The script runs in job mode (the Open Plan doesn't allow sessions), with gate and measurement twirling and XpXm
   dynamical decoupling, and saves counts after every job.
4. Score and compare with the prediction:
   ```
   python evaluate_counts.py counts_ibm_kingston.json
   ```
   This writes `counts_..._scores.json` and a LaTeX table body `counts_..._table.tex` with the columns: circuit, mean
   two-qubit gates, r, P_opt, HV, IGD, hits, archive hits.

## Adding the hardware results to the paper
Put the table body in `latex/tables/tab_hardware.tex` and add a short subsection after "Hardware-Realistic Evaluation"
(in `latex/template_parts/main_template_results.tex`) that compares it with the predicted values (CVaR-VQE r ≈ 0.80,
QAOA p=3 r ≈ 0.66). Then rerun `code/fill_paper.py`, and update limitation (4) in the Discussion.

## Notes
* The angles were trained in noiseless simulation and are run without re-optimization, so the QPU time covers only
  sampling. Retraining on hardware (e.g. CVaR-VQE with COBYLA) would cost hundreds of circuit executions per weight
  vector and is beyond the Open Plan.
* Real devices vary between qubits and drift over time; expect results somewhat worse than the prediction. The
  hardware-realistic model uses median error rates.

## PAD-SQA: decomposed, archive-based quantum-inspired solver

`pad_sqa.py` adds the proposed solver. It needs only NumPy (matplotlib only for the figure).
```
python run_pad.py --counts counts_ibm_fez.json   # main comparison with controls and PAD-QAOA (~1 min)
python run_budget.py                             # exact hits vs evaluation budget, writes fig_pad_budget.pdf (~6 min)
python run_pad.py --check                        # adds a brute-force check of the full-farm front (~3 min more)
```

How it works:
1. **Decompose by coupling.** Zones with K above a threshold form blocks of at most 4 zones: {Farm1-A, Farm1-B}
   (8 qubits) and the Lang cluster (16 qubits). K = 0 between them.
2. **Sample each block** with path-integral SQA on the augmented Tchebycheff cost of all 105 MOEA/D weight vectors
   (H = 13), vectorized over weights and Trotter slices, and keep every replica state at every sweep in the block
   archive. A short reverse-annealing pass then restarts each weight from its 10 neighbours' best states.
3. **Polish inside each block** with Pareto local search (single-gene moves) until no new non-dominated neighbour appears.
4. **Merge.** Objectives add up over uncoupled blocks, so the farm front is ND(front_1 + front_2), with no new objective
   evaluations.

Default settings: 4 Trotter slices, 8 + 4 sweeps, Gamma 1.5 -> 1e-3 (warm restart from 0.3), T = 2e-3, rho = 1e-3.

### Instance data
`farm_model.py` rebuilds both instances. The Lang-cluster needs and couplings were recovered from `objectives_epoch15.npz`:
Eqs. (3)-(5) with the recovered values reproduce all 2^16 stored objective vectors to 7e-12. The Farm1 needs are the rounded
values in Section 4.7 (13.9 / 15.6 mm, 19.9 / 31.1 kg/ha, K = 0.61). The rebuilt full farm has exactly the paper's front:
197 points, HV 1.009, 15 supported points, confirmed by brute force over all 16,777,216 allocations. If you have the
unrounded Farm1 estimates from `run_field.py`, put them in `FARM1` in `farm_model.py` and rerun.

### Results (two-core CPU)
Complete six-zone farm, mean over 5 seeds:

| Method | HV | IGD | Exact hits / 197 | Evaluations |
|---|---|---|---|---|
| MOEA/D (paper settings) | 1.009 | 0.00094 | 176.0 (min 171) | 21,105 |
| MOEA/D + block merge (G = 100 per block) | 1.009 | 0.00000 | 197.0 | 21,210 |
| Random archive + merge, no polish (equal budget) | 0.993 | 0.01874 | 20.8 | 7,662 |
| Random + block polish + merge (equal budget) | 1.009 | 0.00000 | 197.0 | 9,140 |
| PAD-SQA archive only (no polish) | 1.009 | 0.00003 | 195.8 (min 194) | 13,150 |
| **PAD-SQA** | 1.009 | 0.00000 | **197.0 (every seed)** | 13,814 |
| PAD-QAOA (IBM Fez counts for the Lang block) | 1.009 | 0.00000 | 197.0 | 60,439 |

Smallest budget at which the complete front was found in every seed (`run_budget.py`):

| Instance | PAD-SQA | Random + block polish | MOEA/D | MOEA/D + block merge |
|---|---|---|---|---|
| Sub-farm (31 points) | 1,441 | 2,362 | 10,605 | - |
| Complete farm (197 points) | 2,148 | 2,635 | not reached (188.8 at 42,105) | 21,210 |

What the controls show:
* PAD-SQA beats MOEA/D on both instances. It finds the complete front in every seed with 7.4x (sub-farm) and 9.8x
  (full farm) fewer evaluations than MOEA/D needs. On the full farm MOEA/D never finds the complete front.
* The SQA archive is a far better sampler than uniform random sampling: without local search it finds 195.8 of 197
  points, against 20.8 for random sampling at the same budget.
* Random seeds put through the same block polish and merge also find the complete front (2,635 evaluations against
  PAD-SQA's 2,148). At 16-qubit block sizes, most of the gain over MOEA/D therefore comes from exploiting the
  decomposable structure (decomposition, archive and local search), not from the SQA sampler alone.
* Evaluation accounting: MOEA/D counts full objective evaluations. PAD-SQA counts SQA flip proposals / n, plus one
  evaluation per archived state, plus local-search evaluations. PAD-QAOA counts one evaluation per distinct measured
  bitstring, not QPU shots.
* The merge step is exact only because K = 0 between the blocks. A layout with coupled blocks needs a farm-level polish
  and should be tested separately.
