import subprocess, sys

versions = ["0.18.3", "0.18.2", "0.18.1", "0.18.0", "0.17.2", "0.17.1", "0.17.0"]
for v in versions:
    print(f"--- trying qiskit-aer {v} ---")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps",
                    f"qiskit-aer=={v}"])
    r = subprocess.run([sys.executable, "-c",
                        "from qiskit_aer import AerSimulator; AerSimulator(); "
                        "import qiskit_aer; print('OK', qiskit_aer.__version__)"],
                       capture_output=True, text=True)
    if r.returncode == 0:
        print(r.stdout.strip(), "-> this version loads")
        break
    print("blocked:", (r.stderr.strip().splitlines() or ["?"])[-1])
else:
    print("No Aer version loaded.")