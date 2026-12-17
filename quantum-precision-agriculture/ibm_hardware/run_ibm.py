#!/usr/bin/env python3
"""
run_ibm.py - execute the trained 16-qubit QAOA (p = 1, 2, 3) and CVaR-VQE circuits of the paper on IBM Quantum
hardware (or on a local noisy emulator of an IBM device) and save the measurement counts.

  pip install "qiskit>=1.3" "qiskit-ibm-runtime>=0.34" qiskit-aer
  # 1) local dry run on a noisy emulator of an IBM Heron device (no account, no QPU time):
  python run_ibm.py --mode fake --variants p1 --weights 0 12 20 --shots 1024
  # 2) real hardware (IBM Quantum account saved once with QiskitRuntimeService.save_account(...)):
  python run_ibm.py --mode ibm --backend ibm_kingston --shots 4096
  python evaluate_counts.py counts_ibm_kingston.json

Defaults: all 21 weight vectors x {QAOA p=1, p=2, p=3, CVaR-VQE} = 84 circuits + 2 readout-calibration circuits,
4096 shots each, job mode (works on the Open Plan; sessions are not needed), Pauli twirling of gates and measurements
and XpXm dynamical decoupling. The angles were trained in noiseless simulation and are executed without
re-optimisation, so the QPU time is that of sampling only. Use --estimate to print a QPU-time estimate first.

NOTE: written against the Qiskit 1.x/2.x and qiskit-ibm-runtime 0.3x APIs; it could not be executed in the
environment where it was written (no Qiskit, no network). Run the --mode fake dry run first.
"""
import argparse, json, time
from pathlib import Path

from qiskit import QuantumCircuit
try:
    from qiskit.transpiler import generate_preset_pass_manager
except ImportError:                                                   # older Qiskit
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from circuits import qaoa_ops, vqe_ops

HERE = Path(__file__).parent
VARIANTS = {"p1": ("QAOA (p=1)", 1), "p2": ("QAOA (p=2)", 2), "p3": ("QAOA (p=3)", 3), "vqe": ("CVaR-VQE (L=2)", None)}


def build(w, p):
    n = w["n"]; qc = QuantumCircuit(n)
    for g, qs, t in (qaoa_ops(w, p) if p else vqe_ops(w)):
        if g == "h":
            qc.h(qs[0])
        elif g == "rz":
            qc.rz(t, qs[0])
        elif g == "rzz":
            qc.rzz(t, qs[0], qs[1])
        elif g == "rx":
            qc.rx(t, qs[0])
        elif g == "ry":
            qc.ry(t, qs[0])
        elif g == "cz":
            qc.cz(qs[0], qs[1])
    qc.measure_all()
    return qc


def calibration_circuits(n):
    c0 = QuantumCircuit(n); c0.measure_all()
    c1 = QuantumCircuit(n); c1.x(range(n)); c1.measure_all()
    return [c0, c1]


def get_backend(mode, name):
    if mode == "fake":
        from qiskit_ibm_runtime import fake_provider as fp
        for cls in [name, "FakeFez", "FakeTorino", "FakeMarrakesh", "FakeSherbrooke", "FakeBrisbane"]:
            if cls and hasattr(fp, cls):
                return getattr(fp, cls)()
        raise SystemExit("no suitable fake backend found in qiskit_ibm_runtime.fake_provider")
    from qiskit_ibm_runtime import QiskitRuntimeService
    svc = QiskitRuntimeService()
    return svc.backend(name) if name else svc.least_busy(operational=True, simulator=False, min_num_qubits=20)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--job", default=str(HERE / "job_epoch15.json"))
    ap.add_argument("--mode", choices=["fake", "ibm"], default="fake")
    ap.add_argument("--backend", default=None, help="e.g. ibm_kingston (ibm) or FakeFez (fake)")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--weights", nargs="+", type=int, default=list(range(21)))
    ap.add_argument("--shots", type=int, default=4096)
    ap.add_argument("--no-twirling", action="store_true"); ap.add_argument("--no-dd", action="store_true")
    ap.add_argument("--chunk", type=int, default=30, help="circuits per job")
    ap.add_argument("--estimate", action="store_true", help="only transpile and print gate counts / time estimate")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    job = json.load(open(a.job)); backend = get_backend(a.mode, a.backend)
    print(f"backend: {backend.name}  ({backend.num_qubits} qubits)")
    circs, meta = [], []
    for v in a.variants:
        label, p = VARIANTS[v]
        for k in a.weights:
            circs.append(build(job["weights"][k], p)); meta.append(dict(variant=label, k=k))
    for i, c in enumerate(calibration_circuits(job["n"])):
        circs.append(c); meta.append(dict(variant="readout_calibration", k=i))

    pm = generate_preset_pass_manager(optimization_level=3, backend=backend, seed_transpiler=1)
    t = time.time(); isa = pm.run(circs); print(f"transpiled {len(isa)} circuits in {time.time() - t:.0f} s")
    two_q = {"cz", "ecr", "cx", "rzz"}
    for m, c in zip(meta, isa):
        ops = c.count_ops(); m["two_qubit_gates"] = int(sum(v for g, v in ops.items() if g in two_q))
        m["depth"] = int(c.depth()); m["layout"] = c.layout.final_index_layout() if c.layout else None
    tot2 = sum(m["two_qubit_gates"] for m in meta)
    print(f"two-qubit gates: total {tot2}, per circuit max {max(m['two_qubit_gates'] for m in meta)}")
    # rough QPU-time estimate: ~ shots x (circuit duration + ~250 us reset/readout) per circuit
    est = len(isa) * a.shots * 300e-6
    print(f"rough QPU-time estimate: {est / 60:.1f} min for {len(isa)} circuits x {a.shots} shots")
    if a.estimate:
        return

    from qiskit_ibm_runtime import SamplerV2
    sampler = SamplerV2(mode=backend)
    if a.mode == "ibm":
        if not a.no_dd:
            sampler.options.dynamical_decoupling.enable = True
            sampler.options.dynamical_decoupling.sequence_type = "XpXm"
        if not a.no_twirling:
            sampler.options.twirling.enable_gates = True
            sampler.options.twirling.enable_measure = True
            sampler.options.twirling.num_randomizations = "auto"
    out = {"backend": backend.name, "mode": a.mode, "shots": a.shots, "results": []}
    for s in range(0, len(isa), a.chunk):
        jb = sampler.run(isa[s:s + a.chunk], shots=a.shots)
        print(f"submitted job {getattr(jb, 'job_id', lambda: 'local')()} ({s + 1}-{min(s + a.chunk, len(isa))}) ...", flush=True)
        res = jb.result()
        for m, r in zip(meta[s:s + a.chunk], res):
            out["results"].append(dict(m, counts=r.data.meas.get_counts()))
        path = Path(a.out or f"counts_{backend.name}.json")
        json.dump(out, open(path, "w"))                                  # save after every job
    print(f"saved {len(out['results'])} results to {path}")


if __name__ == "__main__":
    main()
