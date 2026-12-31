"""Read an OpenDSS circuit through OpenDSS itself, with the OpenDSSDirect.py package.

OpenDSS runs the script, so line codes, geometries, units, defaults and redirected files mean what
they mean there. The circuit is then solved once with constant-power loads, which is what 3PHUPFFM
has. Tap positions, capacitor states and the power of generators, PV systems and storage are those
of that solution, and :func:`networks.converter.check` compares the converted network with it.

Nodes 1 to 3 of a bus are its phases, node 0 is ground and node 4 is its own neutral.
"""

from collections import Counter
import math
import tempfile

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.csgraph import connected_components

from .builder import FLOATING_STAR_OHM, Builder, ConversionError, listing, warn

SQRT3 = math.sqrt(3)
KM = (1.0, 1.609344, 0.3048, 1.0, 1e-3, 3.048e-4, 2.54e-5, 1e-5, 1e-6)       # none, mi, kft, km, m, ft, in, cm, mm
SWITCH_OHM = 1e-6                     # impedance given to closed switches, which are ideal in the tables
CONVERTED = {"vsource", "line", "transformer", "load", "generator", "pvsystem", "storage", "capacitor", "reactor"}
PROTECTION = {"fuse", "relay", "recloser"}
WITHOUT_EFFECT = PROTECTION | {"monitor", "energymeter", "sensor", "swtcontrol", "regcontrol", "capcontrol",
                               "invcontrol", "expcontrol", "storagecontroller", "gendispatcher"}
OPEN = 1                              # OpenDSS's number for the action and state of a switch control
ACTING = (0, 1)                       # the control modes STATIC and EVENT: in others a snapshot moves no switch
UNSETTLED = 485                       # OpenDSS error number: control iterations exceeded
CURVE_POINTS = 8                      # the most a Q(V) curve can have in 3PHUPFFM
LEFT_OUT = ("Only volt-var control at the inverter's own bus, with a curve in terms of the inverter's full rating "
            "(RefReactivePower=VARMAX), can be converted; these inverters keep their present power")


def from_opendss(path):
    """Convert the circuit that an OpenDSS script builds. Reading a script runs it."""
    try:
        import opendssdirect
        from dss import DSSException
    except ImportError as exc:
        raise ConversionError("OpenDSS files are read by OpenDSS itself. Install it with: "
                              "pip install OpenDSSDirect.py") from exc
    dss = opendssdirect.dss.NewContext()                   # leaves a circuit that the caller has open alone
    with tempfile.TemporaryDirectory() as scratch:         # for the reports that a script may write
        for allow in (dss.Basic.AllowForms, dss.Basic.AllowEditor, dss.Basic.AllowDOScmd, dss.Basic.AllowChangeDir):
            allow(False)
        dss.Basic.DataPath(scratch)
        try:
            dss.Text.Command(f'Redirect "{path.resolve()}"')
            if not dss.Basic.NumCircuits():
                raise ConversionError(f"{path}: the script defines no circuit")
            return _Circuit(dss).tables()
        except DSSException as exc:
            if exc.args[0] == UNSETTLED:
                raise ConversionError(f"{path}: OpenDSS stops at a Solve in the script because the controls do not "
                                      "settle. Take that Solve out; the converter solves the circuit itself") from exc
            raise ConversionError(f"{path}: OpenDSS reports: {' '.join(str(exc.args[-1]).split())}") from exc
        finally:
            dss.Basic.ClearAll()


def _each(kind):
    """Step through the enabled elements of a class; each becomes the active one."""
    found = kind.First()
    while found:
        yield kind.Name()
        found = kind.Next()


def _complex(values):
    return np.array(values[::2]) + 1j * np.array(values[1::2])


class _Circuit:
    def __init__(self, dss):
        self.dss, self.element, self.value = dss, dss.CktElement, dss.Properties.Value
        self.net = Builder(dss.Solution.Frequency())
        self.notes = {}                                    # message: names of the elements it applies to
        self.nodes, self.index, self.twin = {}, {}, {}     # by OpenDSS bus
        self.transformers, self.banks, self.averaging = {}, {}, {}

    def note(self, message, name):
        self.notes.setdefault(message, []).append(name)

    def tables(self):
        unknown = [name for name in self.dss.Circuit.AllElementNames()
                   if name.split(".")[0].lower() not in CONVERTED | WITHOUT_EFFECT and self.enabled(name)]
        if unknown:
            raise ConversionError(f"Equipment without an equivalent in 3PHUPFFM: {listing(unknown)}")
        voltage_dependent = self.solve()
        self.add_buses()
        self.add_source()
        for add, kind in ((self.add_line, self.dss.Lines), (self.add_transformer, self.dss.Transformers),
                          (self.add_bank, self.dss.Capacitors), (self.add_passive, self.dss.Reactors)):
            for name in _each(kind):
                add(name)
        for name in _each(self.dss.Loads):
            bus, start, stop, power = self.injection(name, self.dss.Loads.IsDelta())
            self.net.load(name, bus, start, stop, power.real, power.imag, name in voltage_dependent)
        self.add_generation()
        for name in _each(self.dss.RegControls):
            self.add_regulator(name)
        for name in _each(self.dss.CapControls):
            self.add_bank_control(name)
        for message, names in self.notes.items():
            warn(f"{message}: {listing(names)}.")
        net = self.net.finish()
        net["case_vm_pu"] = self.solution()
        return net

    def enabled(self, name):
        self.dss.Circuit.SetActiveElement(name)
        return self.element.Enabled()

    # ---- solving --------------------------------------------------------------------

    def solve(self):
        """Solve with constant-power loads and ideal switches, controls acting as the script says.
        Return the names of the loads that depend on their voltage in the script."""
        dss, command = self.dss, self.dss.Text.Command
        names = dss.Circuit.AllElementNames()
        for name in names:
            if name.split(".")[0].lower() in PROTECTION:   # their tripping is not part of the network
                dss.Circuit.Disable(name)
        self.settle_switches()
        if not any(self.base_kv(name) for name in dss.Circuit.AllBusNames()):
            command(f"Set VoltageBases=[{' '.join(map(repr, self.ratings()))}]")
            command("CalcVoltageBases")
        voltage_dependent = {name for name in _each(dss.Loads) if int(dss.Loads.Model()) not in (1, 6)}
        if dss.Loads.Count():
            command("BatchEdit Load..* model=1")
        for kind, api in (("Load", dss.Loads), ("Generator", dss.Generators), ("PVSystem", dss.PVsystems),
                          ("Storage", dss.Storages)):
            if api.Count():                                # constant power at any plausible voltage
                command(f"BatchEdit {kind}..* vminpu=0.5 vmaxpu=2")
        for _ in _each(dss.Lines):
            if self.is_switch():
                for impedance in (dss.Lines.R1, dss.Lines.X1, dss.Lines.R0, dss.Lines.X0):
                    impedance(SWITCH_OHM)
                dss.Lines.C1(0)
                dss.Lines.C0(0)
                dss.Lines.Length(1)
        inverters = [name for name in names if name.lower().startswith("invcontrol.") and self.enabled(name)]
        if inverters:
            for name in inverters:
                self.enabled(name)                         # makes it the active element
                self.averaging[name.split(".", 1)[1]] = self.value("MonVoltageCalc").lower() != "max"
            # 3PHUPFFM follows the highest phase; tight tolerances bring the result onto the curve.
            command("BatchEdit InvControl..* MonVoltageCalc=MAX VarChangeTolerance=0.0001 "
                    "VoltageChangeTolerance=0.00001")
        command("Set Mode=Snapshot")
        command("Set MaxControlIter=500")
        dss.Solution.MaxIterations(200)
        dss.Solution.Convergence(1e-9)
        try:
            dss.Solution.Solve()
        except Exception as exc:
            if exc.args[0] != UNSETTLED:
                raise
            warn("The controls in the script keep switching; taps, banks and inverters are held as they were last.")
            command("Set ControlMode=OFF")
            dss.Solution.Solve()
        if not dss.Solution.Converged():
            raise ConversionError("OpenDSS does not converge with constant-power loads")
        return voltage_dependent

    def settle_switches(self):
        """Leave the switches where the script puts them, and take their controls out: a change of the
        solution mode would return each switch to its normal state."""
        control, moves, names = self.dss.SwtControls, [], []
        acting = self.dss.Solution.ControlMode() in ACTING
        for name in _each(control):
            names.append(name)
            if acting and control.Action() != control.State() and not control.IsLocked():   # due at the next solution
                moves.append((control.Action(), control.SwitchedObj(), control.SwitchedTerm()))
        for action, switch, terminal in moves:
            self.dss.Text.Command(f'{"Open" if action == OPEN else "Close"} "{switch}" {terminal}')
        for name in names:
            self.dss.Circuit.Disable(f"SwtControl.{name}")

    def base_kv(self, bus):
        self.dss.Circuit.SetActiveBus(bus)
        return self.dss.Bus.kVBase()                       # phase to ground

    def ratings(self):
        """The line-to-line voltages that the sources and transformers are rated for."""
        dss, bases = self.dss, set()
        for _ in _each(dss.Vsources):
            bases.add(dss.Vsources.BasekV() * (1 if dss.Vsources.Phases() > 1 else SQRT3))
        for _ in _each(dss.Transformers):
            for winding in range(dss.Transformers.NumWindings()):
                dss.Transformers.Wdg(winding + 1)
                rated = dss.Transformers.kV()
                bases |= {rated} if self.element.NumPhases() > 1 else {rated, rated * SQRT3}
        return sorted(bases)

    def solution(self):
        """Voltage magnitudes of the OpenDSS solution in pu, by bus index and phase."""
        size = dict(zip(map(str.lower, self.dss.Circuit.AllNodeNames()), abs(_complex(self.dss.Circuit.AllBusVolts()))))
        known = {}
        for bus, index in self.index.items():
            for node in self.nodes[bus] - {4}:
                volts = size[f"{bus}.{node}"]
                if volts > 1:
                    known[index, node] = volts / (self.net.bus_kv[index] * 1000 / SQRT3)
        return pd.Series(known)

    # ---- buses and terminals --------------------------------------------------------

    def add_buses(self):
        dss, names = self.dss, [name.lower() for name in self.dss.Circuit.AllBusNames()]
        number = {name: i for i, name in enumerate(names)}
        base, live, xy, ratings = np.zeros(len(names)), np.zeros(len(names), bool), {}, self.ratings()
        for i, name in enumerate(names):
            base[i] = round(self.base_kv(name) * SQRT3, 9)
            nodes = self.nodes[name] = set(dss.Bus.Nodes())
            if not nodes <= {1, 2, 3, 4}:
                raise ConversionError(f"Bus {name} has nodes {sorted(nodes)}; only 1 to 3 (phases), 4 (neutral) and 0 "
                                      "(ground) can be converted")
            volts = max(abs(_complex(dss.Bus.Voltages()))[np.array(dss.Bus.Nodes()) < 4], default=0)
            live[i] = volts > 1
            if live[i] and not 0.7 < volts * SQRT3 / 1000 / max(base[i], 1e-9) < 1.4:
                base[i] = min(ratings, key=lambda kv: abs(volts * SQRT3 / 1000 / kv - 1))
                self.note("The voltage bases in the script do not fit these buses, which take a source or transformer "
                          "rating as theirs", name)
            if dss.Bus.Coorddefined():
                xy[name] = dss.Bus.X(), dss.Bus.Y()

        # OpenDSS picks the base of a bus from its voltage, so one without a supply has a meaningless
        # base. Whatever lines and switches join shares the base of its live buses.
        ends = []
        for kind in (dss.Lines, dss.Reactors, dss.Capacitors):
            for _ in _each(kind):
                buses = [number[bus] for bus in self.bus_names()]
                ends.append((buses[0], buses[-1]))
        rows, columns = zip(*ends) if ends else ((), ())
        graph = sparse.coo_matrix((np.ones(len(rows)), (rows, columns)), shape=(len(names),) * 2)
        group = connected_components(graph, directed=False)[1]
        choice = {}
        for i in np.flatnonzero(live & (base > 0)):
            choice.setdefault(group[i], Counter())[base[i]] += 1
        default = max(base)
        for i, name in enumerate(names):
            vn_kv = choice[group[i]].most_common(1)[0][0] if group[i] in choice else default
            neutral = FLOATING_STAR_OHM if 4 in self.nodes[name] else 0.0
            self.index[name] = self.net.bus(name, vn_kv, self.nodes[name] - {4}, neutral, xy.get(name))

    def bus_names(self):
        """The bus at each terminal of the active element."""
        return [name.split(".")[0].lower() for name in self.element.BusNames()]

    def conductors(self):
        """[(bus, nodes)] for each terminal of the active element."""
        nodes, size = self.element.NodeOrder(), self.element.NumConductors()
        return [(bus, list(nodes[k * size:(k + 1) * size])) for k, bus in enumerate(self.bus_names())]

    def at(self, bus, nodes):
        """The converted bus and phases for conductors on ``nodes`` of an OpenDSS bus.

        The neutral of a converted bus is node 4 where there is one. Equipment that uses ground at
        such a bus goes on a twin with the same phases and a grounded neutral.
        """
        index = self.index[bus]
        if 0 in nodes and 4 in self.nodes[bus]:
            if 4 in nodes:
                raise ConversionError(f"{self.element.Name()} connects to both the neutral and the ground of bus {bus}")
            if bus not in self.twin:
                phases = self.net.bus_phases[index]
                self.twin[bus] = self.net.bus(f"{bus}:ground", self.net.bus_kv[index], phases)
                self.net.switch(f"{bus}:ground", index, self.twin[bus], phases)
            index = self.twin[bus]
        return index, [node % 4 for node in nodes]

    def admittance(self):
        y = _complex(self.element.YPrim())
        size = math.isqrt(len(y))
        return y.reshape(size, size)

    # ---- source, lines and passive elements -------------------------------------------

    def add_source(self):
        dss, names = self.dss, list(_each(self.dss.Vsources))
        if len(names) != 1:
            raise ConversionError(f"3PHUPFFM has one source; the circuit has {len(names)}: {listing(names)}")
        dss.Vsources.First()
        (bus, nodes), *other = self.conductors()
        if sorted(nodes) != [1, 2, 3] or any(any(to) for _, to in other):
            raise ConversionError(f"Source {names[0]} is not connected from three phases to ground")
        index, _ = self.at(bus, nodes)
        order = np.argsort(nodes)
        angle = np.deg2rad(dss.Vsources.AngleDeg()) - 2 * np.pi / 3 * np.arange(3)
        voltage = dss.Vsources.PU() * dss.Vsources.BasekV() / self.net.bus_kv[index] * np.exp(1j * angle)
        a = np.exp(2j * np.pi / 3)
        to_phase = np.array([[1, 1, 1], [1, a * a, a], [1, a, a * a]])
        sequence = np.linalg.solve(to_phase, np.linalg.inv(self.admittance()[:3, :3]) @ to_phase)
        self.net.source(names[0], index, voltage[order], sequence[1, 1], sequence[0, 0], sequence[2, 2])

    def is_switch(self):
        """Whether the active line is a switch between the same phases of two buses."""
        ends = self.conductors()
        return self.dss.Lines.IsSwitch() and ends[0][1] == ends[1][1] and 0 not in ends[0][1]

    def add_line(self, name):
        lines, ends = self.dss.Lines, self.conductors()
        closed = [not any(self.element.IsOpen(terminal, k + 1) for terminal in (1, 2)) for k in range(len(ends[0][1]))]
        if not all(closed):
            self.note("Open in OpenDSS and open in the conversion", name)
        (a, start), (b, stop) = (self.at(*end) for end in ends)
        if self.is_switch():
            return self.net.switch(name, a, b, start, closed)
        count, per_km = len(start), 1 / KM[int(lines.Units())]
        r, x, c = (np.reshape(matrix, (count, count)) * per_km for matrix in (lines.RMatrix(), lines.XMatrix(),
                                                                               lines.CMatrix()))
        z, y = r + 1j * x, 2j * np.pi * self.net.f_hz * c * 1e-9
        loose = [k for k in range(count) if ends[0][1][k] or ends[1][1][k]]
        if len(loose) < count:                             # a conductor grounded at both ends
            kept, grounded = np.ix_(loose, loose), [k for k in range(count) if k not in loose]
            z = z[kept] - z[np.ix_(loose, grounded)] @ np.linalg.solve(z[np.ix_(grounded, grounded)],
                                                                       z[np.ix_(grounded, loose)])
            y, start, stop, closed = y[kept], *([items[k] for k in loose] for items in (start, stop, closed))
        if not all(closed):
            end = self.net.bus(f"{name}:open", self.net.bus_kv[b], self.net.bus_phases[b])
            self.net.switch(name, end, b, stop, closed)
            b = end
        self.series(name, a, b, start, stop, z, y, lines.LineCode() or lines.Geometry() or name,
                    lines.Length() / per_km, lines.NormAmps() / 1000)

    def series(self, name, a, b, start, stop, z, y, type_name, length_km=1.0, max_i_ka=None):
        """Add a line; ``z`` and ``y`` are per km, or in all with the default length."""
        z, y = (np.vectorize(lambda v: complex(f"{v:.10g}"))(m) for m in (z, y))      # one type per line code
        kind = self.net.matrix_type(type_name, z, y, max_i_ka)
        self.net.line(name, a, b, start, "matrix", kind, length_km, stop)

    def add_passive(self, name):
        """Add a reactor, or a capacitor without control, from its admittance."""
        y, ends = self.admittance(), self.conductors()
        if not np.any(y):
            return
        ends = [(bus, nodes) for bus, nodes in ends if any(nodes)] or ends[:1]
        if len({bus for bus, _ in ends}) > 1:
            (a, start), (b, stop) = (self.at(*end) for end in ends)
            count = len(start)
            return self.series(name, a, b, start, stop, np.linalg.inv(-y[:count, count:]), np.zeros((count, count)),
                               name)
        bus = ends[0][0]
        every = np.array(self.element.NodeOrder())
        nodes = [int(node) for node in np.unique(every) if node]
        if not nodes:
            return
        member = np.array([every == node for node in nodes], float)
        y = member @ y @ member.T
        if nodes == [4]:
            return self.net.ground(self.index[bus], 1 / y[0, 0])
        size = abs(y).max()
        if 4 not in nodes and abs(y - np.diag(np.diag(y))).max() < 1e-9 * size:
            at, phases = self.at(bus, [*nodes, 0])
            power = np.diag(y) * self.net.bus_kv[at] ** 2 / 3
            return self.net.shunt(name, at, phases[:-1], power.real, power.imag)
        # Shunts in the tables run from phase to ground. The charging of a line has any connection,
        # so a delta or a floating star is the charging of a very short line to a bus of its own.
        at, phases = self.at(bus, nodes)
        end = self.net.bus(f"{name}:bank", self.net.bus_kv[at], phases, FLOATING_STAR_OHM if 4 in nodes else 0.0)
        self.series(name, at, end, phases, phases, np.eye(len(nodes)) * 1e-6 / size, y, name)

    def add_bank(self, name):
        """Add a capacitor; a star to ground is kept with its state, so that a control can switch it."""
        capacitors, (first, *other) = self.dss.Capacitors, self.conductors()
        count = self.element.NumPhases()
        if capacitors.IsDelta() or capacitors.NumSteps() > 1 or 0 in first[1] or any(any(to) for _, to in other):
            return self.add_passive(name)
        at, phases = self.at(first[0], [*first[1], 0])
        rated = capacitors.kV() / (SQRT3 if count > 1 else 1)
        self.banks[name.lower()] = self.net.shunt(name, at, phases[:-1], 0.0, capacitors.kvar() / count / 1000, rated,
                                                  closed=all(map(bool, capacitors.States())))

    # ---- transformers ---------------------------------------------------------------

    def add_transformer(self, name):
        api, phases, ends = self.dss.Transformers, self.element.NumPhases(), self.conductors()
        count = api.NumWindings()
        if count > 3:
            raise ConversionError(f"Transformer {name}: {count} windings; at most three can be converted")
        windings = []
        for k in range(count):
            api.Wdg(k + 1)
            delta, step = api.IsDelta(), (api.MaxTap() - api.MinTap()) / max(api.NumTaps(), 1)
            windings.append({"delta": delta, "r": api.R(), "kva": api.kVA(), "tap": api.Tap(),
                             "vn_kv": api.kV() / (SQRT3 if phases > 1 and not delta else 1),
                             "step": step, "range": (api.MinTap(), api.MaxTap()), "rneut": (api.Rneut(), api.Xneut())})
        if count == 2:
            x = [api.Xhl() / 2] * 2
        else:                                              # the star equivalent of the three short-circuit tests
            hl, ht, lt = api.Xhl(), api.Xht(), api.Xlt()
            x = [(hl + ht - lt) / 2, (hl + lt - ht) / 2, (ht + lt - hl) / 2]
            if min(x) < -1e-9:
                raise ConversionError(f"Transformer {name}: the star equivalent of XHL={hl:g}, XHT={ht:g} and "
                                      f"XLT={lt:g} % has a negative reactance, which 3PHUPFFM cannot represent")
        # OpenDSS states every impedance on the rating of the first winding.
        for winding, reactance in zip(windings, x):
            winding["z"] = complex(winding["r"], max(reactance, 0.0)) or 1e-4j
        kva = windings[0]["kva"] / phases
        core, magnetising = float(self.value("%noloadloss")), float(self.value("%imag"))
        wiring = self.wiring(name, windings, kva * 1000, phases, complex(core, -magnetising) / 100)
        rows = []
        for winding, pairs, (bus, nodes) in zip(windings, wiring, ends):
            index, at = self.at(bus, nodes[:phases] if winding["delta"] and phases > 2 else nodes)
            step = 100 * winding["step"]
            tap = {"tap_pos": 100 * (winding["tap"] - 1) / step, "tap_step_percent": step,
                   "tap_min": round(100 * (winding["range"][0] - 1) / step),
                   "tap_max": round(100 * (winding["range"][1] - 1) / step)} if step > 0 else {}
            if tap and abs(tap["tap_pos"] - round(tap["tap_pos"])) < 1e-6:
                tap["tap_pos"] = round(tap["tap_pos"])
            rows.append({"bus": index, "pairs": [(at[a], at[b]) for a, b in pairs], "vn_kv": winding["vn_kv"],
                         "vk_percent": abs(winding["z"]), "vkr_percent": winding["z"].real, **tap})
            if not winding["delta"] and nodes[-1] == 4 and winding["rneut"][0] >= 0:
                self.net.ground(self.index[bus], complex(*winding["rneut"]))
        index = self.net.windings(name, kva / 1000, rows, core / 100 * kva, math.hypot(core, magnetising))
        self.transformers[name.lower()] = (index, phases, [row["pairs"] for row in rows])

    def wiring(self, name, windings, va, phases, magnetising):
        """The conductors (from, to) of every coil, by winding.

        A delta coil runs to the next or to the previous phase, depending on the vector group. The
        choice, like the ratings and impedances, has to reproduce the admittance matrix of OpenDSS.
        """
        actual, size = self.admittance(), phases + 1
        admittance = np.array([100 / w["z"] for w in windings])
        core = np.diag(admittance) - np.outer(admittance, admittance) / (admittance.sum() + magnetising)
        volts = np.array([w["vn_kv"] * 1000 for w in windings])
        # Conductors that carry a phase; the grounding of a neutral is handled apart.
        checked = [k * size + p for k, w in enumerate(windings) for p in range(size)
                   if p < phases or (w["delta"] and phases < 3)]
        scale = np.repeat(volts, size)
        actual = (actual * np.outer(scale, scale) / va)[np.ix_(checked, checked)]
        for step in (1, -1):
            pairs = [[(p, (p + step) % phases if phases > 2 else p + 1) if w["delta"] else (p, phases)
                      for p in range(phases)] for w in windings]
            expected = np.zeros((len(windings) * size,) * 2, complex)
            for p in range(phases):
                ports = np.zeros((len(windings), len(expected)))
                for k, w in enumerate(windings):
                    a, b = pairs[k][p]
                    ports[k, k * size + a], ports[k, k * size + b] = 1 / w["tap"], -1 / w["tap"]
                expected += ports.T @ core @ ports
            if abs(expected[np.ix_(checked, checked)] - actual).max() < 5e-3 * abs(actual).max():
                return pairs
        raise ConversionError(f"Transformer {name}: its connection could not be reproduced")

    # ---- loads and generation ---------------------------------------------------------

    def injection(self, name, delta):
        """Bus, phases and constant power (MVA per coil) of the active load or generator."""
        (bus, nodes), *_ = self.conductors()
        count = self.element.NumPhases()
        pairs = [(p, (p + 1) % len(nodes)) if delta else (p, len(nodes) - 1) for p in range(count)]
        index, at = self.at(bus, nodes)
        ends = [(at[a], at[b]) if at[a] else (at[b], at[a]) for a, b in pairs]
        if any(a == b for a, b in ends):
            raise ConversionError(f"{self.element.Name()} is short-circuited")
        return index, *zip(*ends), _complex(self.element.Powers()).sum() / count / 1000

    def add_generation(self):
        dss, curves, groups, watched = self.dss, self.inverter_curves(), {}, {}
        for name in _each(dss.Generators):
            bus, start, stop, power = self.injection(name, not self.is_wye())
            self.net.sgen(name, bus, start, stop, -power.real, -power.imag)
        for kind, prefix in ((dss.PVsystems, "pvsystem"), (dss.Storages, "storage")):
            for name in _each(kind):
                bus, start, stop, power = self.injection(name, not self.is_wye())
                curve = curves.get(f"{prefix}.{name.lower()}")
                count, kva = len(start), float(self.value("kVA"))
                index = self.net.sgen(name, bus, start, stop, -power.real, -power.imag, kva / count / 1000)
                if curve is None:
                    continue
                control, x, y, monitored, monitored_volts = curve
                # The curve is in pu of the inverter's rated voltage and reactive power.
                rated = float(self.value("kV")) / (SQRT3 if stop[0] == 0 and count > 1 else 1)
                if monitored and max(abs(volts / 1000 / rated - 1) for volts in monitored_volts) > 1e-2:
                    self.note(LEFT_OUT, control)
                    continue
                x = np.array(x) * rated / (self.net.bus_kv[bus] / (SQRT3 if stop[0] == 0 else 1))
                available = [float(self.value(key)) for key in ("kvarMax", "kvarMaxAbs")]
                y = np.array([q * available[q < 0] / kva for q in y])
                own = self.bus_names()[0]
                key = (control, own) if monitored else (control, own, name)
                groups.setdefault(key, (x, y, [], monitored))[2].append(index)
                watched.setdefault(key, set()).update((own, frozenset(pair) - {0}) for pair in zip(start, stop))
                if len(watched[key]) > 1 and self.averaging.get(control):
                    self.note("OpenDSS controls these inverters by the average of several phases; 3PHUPFFM uses the "
                              "highest", control)
        for key, (x, y, members, monitored) in groups.items():
            if monitored and monitored != watched[key]:
                self.note(LEFT_OUT, key[0])
            else:
                self.net.volt_var(members, x, y)

    def is_wye(self):
        return self.value("conn").strip().lower()[:1] in ("w", "y", "l")                # wye, y or ln

    def inverter_curves(self):
        """{inverter: (control, voltages, reactive powers, monitored (bus, phases) and their rated
        voltages)} for volt-var controls."""
        dss, found = self.dss, {}
        names = [name for name in dss.Circuit.AllElementNames()
                 if name.lower().startswith(("invcontrol.", "expcontrol.")) and self.enabled(name)]
        for name in names:
            self.dss.Circuit.SetActiveElement(name)
            if name.lower().startswith("expcontrol."):
                self.note(LEFT_OUT, name.split(".", 1)[1])
                continue
            get = {key: self.value(key).strip("[]() ").lower() for key in (
                "DERList", "Mode", "CombiMode", "VVC_Curve1", "Voltage_CurveX_Ref", "Hysteresis_Offset",
                "RefReactivePower", "MonBus", "MonBusesVbase")}
            x, y = [], []
            if get["VVC_Curve1"]:
                dss.XYCurves.Name(get["VVC_Curve1"])
                x, y = list(dss.XYCurves.XArray()), list(dss.XYCurves.YArray())
            suits = (get["Mode"] == "voltvar" and not get["CombiMode"] and get["Voltage_CurveX_Ref"] == "rated"
                     and float(get["Hysteresis_Offset"]) == 0 and get["RefReactivePower"].startswith("varmax")
                     and 2 <= len(x) <= CURVE_POINTS and np.all(np.diff(x) > 0))
            if not suits:
                self.note(LEFT_OUT, name.split(".", 1)[1])
                continue
            monitored = [item.split(".") for item in get["MonBus"].replace(",", " ").split()]
            monitored = {(bus, frozenset(map(int, nodes)) - {0}) for bus, *nodes in monitored}
            volts = [float(item) for item in get["MonBusesVbase"].replace(",", " ").split()]
            for inverter in get["DERList"].replace(",", " ").split():
                found[inverter] = (name.split(".", 1)[1], x, y, monitored, volts or [0.0])
        return found

    # ---- controls ---------------------------------------------------------------------

    def add_regulator(self, name):
        api = self.dss.RegControls
        index, phases, pairs = self.transformers[api.Transformer().lower()]
        monitored = api.MonitoredBus().strip()
        if api.ForwardR() or api.ForwardX() or float(self.value("LDC_Z") or 0):
            reason = "line-drop compensation"
        elif monitored:
            reason = "a remote bus"
        elif not api.Winding() == api.TapWinding() == 2 or len(pairs) != 2 or any(stop for _, stop in pairs[1]):
            reason = "taps or a measurement elsewhere than on a second winding from phase to neutral"
        else:
            bus, _ = self.net.low_side[index]
            volts = self.net.bus_kv[bus] * 1000 / SQRT3 / api.PTRatio()
            band = [(api.ForwardVreg() + side * api.ForwardBand() / 2) / volts for side in (-1, 1)]
            if phases > 1:
                self.note("OpenDSS regulates these by one phase; 3PHUPFFM keeps the lowest and the highest phase in "
                          "the band", name)
            return self.net.tap_control(index, *band, mode="gang" if phases > 1 else "phase")
        self.note(f"Regulators with {reason} stay at the tap that OpenDSS found", name)

    def add_bank_control(self, name):
        api = self.dss.CapControls
        bank = self.banks.get(api.Capacitor().lower())
        kind, phase = self.value("type").strip().lower(), self.value("PTphase").strip().lower()
        on, off = api.ONSetting(), api.OFFSetting()
        if on >= off:                                      # not a voltage band, such as the defaults 300 and 200
            on, off = api.Vmin(), api.Vmax()
        if not kind.startswith("volt") or bank is None or phase in ("max", "min") or on >= off:
            return self.note("Capacitor controls other than by voltage are left out; the banks keep their state", name)
        terminal, ratio = api.MonitoredTerm(), api.PTRatio()
        self.dss.Circuit.SetActiveElement(api.MonitoredObj())
        bus, nodes = self.conductors()[terminal - 1]
        index, at = self.at(bus, [node for node in nodes if node % 4])
        phases = at if phase == "avg" else [at[min(int(phase), len(at)) - 1]]
        volts = self.net.bus_kv[index] * 1000 / SQRT3 / ratio
        self.net.bank_control(bank, index, phases, on / volts, off / volts)
