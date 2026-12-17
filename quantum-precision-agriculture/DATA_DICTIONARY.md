# Data dictionary

## 1. Field dataset (`data/field_dataset/`)

One row per zone and 4-day decision epoch: 6 zones (probes) x 24 epochs = 144 zone-epochs from 11 July 2026, of
which 114 have all 18 inputs. Sites: Farm1 in Rongla village (30.398 N, 76.365 E); Farm2 and Farm3 in Lang village
(30.422 N, 76.361-76.363 E), near Patiala, Punjab, India. Each probe defines one 0.4 ha management zone.

The column names below are suggested. If your file uses other names, update this table to match it.

| Column | Description | Unit | Source |
|---|---|---|---|
| `zone` | probe / zone: Farm1-A, Farm1-B, Farm2-A, Farm2-B, Farm3-A, Farm3-B | - | - |
| `epoch` | decision epoch index, 1-24 | - | - |
| `epoch_start`, `epoch_end` | first and last day of the epoch | date | - |
| `pH` | soil pH | - | in-situ probe |
| `EC` | electrical conductivity | dS m-1 | in-situ probe |
| `T_soil` | soil temperature | deg C | in-situ probe |
| `Moisture` | volumetric soil moisture | % VWC | in-situ probe |
| `N`, `P`, `K` | available nitrogen, phosphorus, potassium (mg kg-1 x 2.25, 0.15 m layer, bulk density 1.5 g cm-3) | kg ha-1 | in-situ probe |
| `ARI` | Anthocyanin Reflectance Index | - | Sentinel-2 L2A |
| `CAI` | Cellulose Absorption Index, NDTI proxy | - | Sentinel-2 L2A |
| `CIRE` | Chlorophyll Index Red Edge | - | Sentinel-2 L2A |
| `DWSI` | Disease-Water Stress Index | - | Sentinel-2 L2A |
| `EVI` | Enhanced Vegetation Index | - | Sentinel-2 L2A |
| `GCVI` | Green Chlorophyll Vegetation Index | - | Sentinel-2 L2A |
| `MCARI` | Modified Chlorophyll Absorption Reflectance Index | - | Sentinel-2 L2A |
| `SIPI` | Structure Insensitive Pigment Index | - | Sentinel-2 L2A |
| `T2M` | air temperature at 2 m | deg C | NASA POWER |
| `RH2M` | relative humidity at 2 m | % | NASA POWER |
| `PS` | surface pressure | kPa | NASA POWER |
| `W_star` | irrigation need, model-derived (FAO-56 Hargreaves ET0, EVI crop coefficient, root-zone deficit to 25% VWC, 80% effective rain) | mm per epoch | label |
| `F_star` | fertilizer need, model-derived (N/P/K soil-test deficits to 260/26/290 kg ha-1 and red-edge chlorophyll deficit) | kg ha-1 | label |
| `W_hat`, `F_hat` | out-of-fold random-forest estimates of the needs, used by all optimization instances | as above | model |

Missing values are left empty. Satellite index gaps longer than 20 days were not filled.

## 2. Optimization instance, epoch 15 (`ibm_hardware/objectives_epoch15.npz`)

16-qubit Farm2/Farm3 sub-farm (4 zones), epoch 15 (9-12 September 2026). NumPy archive:

| Key | Shape | Description |
|---|---|---|
| `Fn` | 65536 x 3 | normalized objectives (yield loss, water use, environmental load) of every allocation; row i = allocation whose bit q is qubit q |
| `PF` | 31 x 3 | exact Pareto front |

Encoding: zone z uses qubits 4z, 4z+1 for the irrigation level (w = 5 x level mm) and 4z+2, 4z+3 for the fertilizer
level (f = 12 x level kg ha-1).

## 3. Trained circuits (`ibm_hardware/job_epoch15.json`)

`weights` holds 21 entries, one per weight vector:

| Field | Description |
|---|---|
| `k`, `weight` | weight index and weight vector (lambda1, lambda2, lambda3) |
| `n` | number of qubits (16) |
| `mean`, `std`, `const` | standardization of the scalarized cost |
| `a`, `b` | Ising coefficients: linear terms, and quadratic terms as [i, j, value] |
| `Cmin`, `Cmax` | minimum and maximum of the scalarized cost (for the approximation ratio) |
| `qaoa` | trained QAOA angles for p = 1, 2, 3 |
| `vqe` | trained CVaR-VQE parameters (2 layers) |

## 4. Hardware and emulator counts (`ibm_hardware/counts_*.json`)

| File | Contents |
|---|---|
| `counts_ibm_fez.json` | IBM Fez measurements, 4096 shots per circuit |
| `counts_fake_fez.json`, `counts_fake_full.json` | noisy-emulator runs (FakeFez) |
| `*_scores.json`, `*_table.tex` | scores written by `evaluate_counts.py`: approximation ratio, P_opt, HV, IGD, Pareto hits |

Each file holds `backend`, `mode`, `shots` and `results`. Each result has `variant` (circuit family, or
`readout_calibration`), `k` (weight index), `two_qubit_gates`, `depth`, `layout` (physical qubits) and `counts`
(bitstring: count, with qubit 0 as the rightmost character).

## 5. PAD-SQA results (`results/pad_sqa/`)

`pad_results.json` and `pad_budget.json` hold the means and standard deviations behind the PAD-SQA tables. The
`.tex` files are the LaTeX table rows, and `fig_pad_budget.pdf` is the budget figure.
