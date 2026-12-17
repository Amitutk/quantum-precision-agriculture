from getpass import getpass
from qiskit_ibm_runtime import QiskitRuntimeService

token = getpass("Paste your NEW IBM Quantum API key (hidden): ").strip()
instance = input("Paste your instance CRN: ").strip()
QiskitRuntimeService.save_account(channel="ibm_quantum_platform", token=token,
                                  instance=instance, set_as_default=True, overwrite=True)
service = QiskitRuntimeService()
print("Saved. Devices available to you:", [b.name for b in service.backends()])