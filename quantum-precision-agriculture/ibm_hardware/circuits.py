"""Gate-level description of the trained circuits (shared by the NumPy self-check and the Qiskit builder).

Conventions (identical to Qiskit): RZ(t)=exp(-i t Z/2), RZZ(t)=exp(-i t ZZ/2), RX(t)=exp(-i t X/2),
RY(t)=exp(-i t Y/2); qubit q is bit q of the basis index (little-endian), so a Qiskit count key k maps to
basis index int(k, 2).
QAOA layer l:  exp(-i gamma_l Cs) with Cs = (C - mean)/std = const + sum_i a_i Z_i + sum_ij b_ij Z_i Z_j
               -> RZ(2 gamma a_i / std) on i, RZZ(2 gamma b_ij / std) on (i, j); mixer exp(-i beta X) -> RX(2 beta).
"""


def qaoa_ops(w, p):
    """w: one weight entry of job.json. Returns [(gate, qubits, angle)]."""
    n = w["n"]; x = w["qaoa"][str(p)]; g, b = x[:p], x[p:]
    ops = [("h", (q,), None) for q in range(n)]
    for l in range(p):
        for i, a in enumerate(w["a"]):
            if abs(a) > 1e-12:
                ops.append(("rz", (i,), 2 * g[l] * a / w["std"]))
        for i, j, v in w["b"]:
            ops.append(("rzz", (i, j), 2 * g[l] * v / w["std"]))
        for q in range(n):
            ops.append(("rx", (q,), 2 * b[l]))
    return ops


def vqe_ops(w, L=2):
    n = w["n"]; th = w["vqe"]
    ops = []
    for l in range(L + 1):
        for q in range(n):
            ops.append(("ry", (q,), th[l * n + q]))
        if l < L:
            for q in range(n):
                ops.append(("cz", (q, (q + 1) % n), None))
    return ops
