"""Print REFERENCE for test_opendss.py. Needs OpenDSSDirect.py, which the project itself does not use."""
import ast
from pathlib import Path

import numpy as np
import opendssdirect as dss

source = Path(__file__).with_name("test_opendss.py").read_text()
tree = ast.parse(source)
scope = {}
for node in tree.body:
    if isinstance(node, ast.Assign) and node.targets[0].id in ("SPLIT", "THREE", "FILES"):
        exec(compile(ast.Module([node], []), "files", "exec"), scope)
files = scope["FILES"]


def commands(name):
    for line in files[name].splitlines():
        if line.startswith("Redirect "):
            yield from commands(line.split()[1])
        elif line and not line.startswith(("Buscoords", "Solve", "New CapControl", "New RegControl")):
            yield line


for command in commands("Master.dss"):
    dss.Text.Command(command)
for command in ("Line.pad.linecode=padswitch_3_3", "Load.b.phases=1", "Load.b.kv=0.240178", "Load.b.bus1=s2x.1.2",
                "Set controlmode=off", "Set tolerance=1e-9", "Set maxiterations=200", "Solve"):
    dss.Text.Command(command)
assert dss.Solution.Converged()
kv = {"s": 0.208, "t": 0.48}
print("REFERENCE = {")
for bus in dss.Circuit.AllBusNames():
    dss.Circuit.SetActiveBus(bus)
    volts = np.reshape(dss.Bus.Voltages(), (-1, 2)) @ [1, 1j] / (kv.get(bus[0] if bus != "src" else "", 12.47) * 1e3 / 3**0.5)
    print("    " + " ".join(f"({bus!r}, {p}): ({abs(v):.6f}, {np.angle(v, deg=True):.4f})," for p, v in zip(dss.Bus.Nodes(), volts)))
print("}")
