import subprocess, sys

versions = ["2.5", "2.4", "2.3", "2.2", "2.1", "2.0", "1.4", "1.3"]
for v in versions:
    print(f"--- trying qiskit {v}.* ---")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"qiskit=={v}.*"])
    r = subprocess.run([sys.executable, "-c",
                        "import qiskit, qiskit_aer; print('OK', qiskit.__version__)"],
                       capture_output=True, text=True)
    if r.returncode == 0:
        print(r.stdout.strip(), "-> this version loads")
        break
    print("blocked:", (r.stderr.strip().splitlines() or ["?"])[-1])
else:
    print("No version loaded. Use WSL/Colab or ask IT.")