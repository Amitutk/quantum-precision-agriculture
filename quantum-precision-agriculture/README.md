# Classical and Quantum-Assisted Multiobjective Resource Allocation in Precision Agriculture

Code and data for the manuscript

> *Comparative Analysis of Classical and Quantum-Assisted Algorithms for Multiobjective Resource Allocation in
> Precision Agriculture*, submitted to **Sensors** (MDPI), 2026.

The study allocates irrigation water and fertilizer across six management zones of three trial farms near Patiala,
Punjab, India (2026 kharif season). It uses soil-probe, Sentinel-2 and NASA POWER data, and compares classical
solvers (exact enumeration, NSGA-II, MOEA/D and others), quantum-assisted solvers (QAOA, CVaR-QAOA, CVaR-VQE,
HD-QAOA, run on a simulator and on IBM Fez hardware) and the quantum-inspired PAD-SQA solver.

## Repository layout

| Folder | Contents |
|---|---|
| `data/field_dataset/` | processed zone-epoch dataset: 18 inputs, need labels and RF need estimates (see `DATA_DICTIONARY.md`) |
| `pipeline/` | data pipeline: Sentinel-2 extraction in Google Earth Engine, NASA POWER download, probe-data cleaning |
| `solvers/` | classical and quantum-assisted solvers, state-vector simulator, noise model, table and figure scripts |
| `ibm_hardware/` | the 84 trained circuits, IBM Quantum run and scoring scripts, measured IBM Fez counts, and PAD-SQA |
| `results/pad_sqa/` | PAD-SQA vs MOEA/D results, LaTeX table bodies and the budget figure |

The scripts in `ibm_hardware/` read their data files from their own folder, so keep that folder's files together.

## Reproducing the results

Python 3.10 or newer.
```
pip install -r requirements.txt
```
`ibm_hardware/requirements-windows.txt` lists the exact package versions used for the hardware runs.

| Paper item | Command (run inside the folder named) |
|---|---|
| Hardware scores (Section 4.6) | `ibm_hardware/`: `python evaluate_counts.py counts_ibm_fez.json` |
| Re-run circuits on a noisy emulator | `ibm_hardware/`: `python run_ibm.py --mode fake` |
| Re-run on IBM hardware (needs an IBM Quantum account) | `ibm_hardware/`: `python save_account.py`, then `python run_ibm.py --mode ibm` |
| PAD-SQA vs MOEA/D table (Section 4.8) | `ibm_hardware/`: `python run_pad.py --counts counts_ibm_fez.json` |
| PAD-SQA budget table and figure | `ibm_hardware/`: `python run_budget.py` |
| Need estimation, other tables and figures | see `solvers/README.md` |

IBM Fez job identifiers: `dcab02a47qes73bkqdcg`, `dcab1hko36ts73d3s02g`, `dcab2lsaia7s73er3e10`.

## Data availability

The processed field dataset, the optimization instances and the measured hardware counts are in this repository.
Raw probe records (974,574 logger records) are available from the corresponding author on reasonable request.

## Licences

Code: MIT licence (`LICENSE`). Data: Creative Commons Attribution 4.0 (`LICENSE-DATA.md`).

## Citation

Please cite the paper and this archive (`CITATION.cff`). The DOI is assigned by Zenodo when a GitHub release
is published.
