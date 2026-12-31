"""Generate synthetic distribution feeders across the world's MV / LV / frequency systems.

    python -m threephupffm.synthetic --out networks/synthetic
    python -m threephupffm.corpus --source synthetic=networks/synthetic --out corpus

The staging follows GridSFM's data pipeline (microsoft/GridSFM, power_grid/US/
topology_solver_pipeline): a raw grid, then the *smallest* relaxation on a fixed ladder with
which a strict solve from a cold start succeeds, then seeded scenarios. GridSFM starts from
OpenStreetMap transmission grids and solves AC-OPF. Here stage 1 synthesises the feeder
(there is no open map of MV/LV networks), stage 2 checks the exact unbalanced power flow
with its controls, and stage 3 is `threephupffm.corpus`, which reads these files as they are.

Frequency enters through the physics: line matrices come from conductor geometry (Carson's
equations with earth return, Maxwell potential coefficients) at the feeder's frequency.
`f_hz` alone would change nothing, because the loader takes matrix line types as given.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .physics import settle
from .smartds import export_network, load_smartds

SN_MVA = 100.0
SQ3 = np.sqrt(3)
SEED = 20261228


# ---------------------------------------------------------------- voltage systems

@dataclass(frozen=True)
class MV:
    """A primary system. `wye`: four-wire with a multigrounded neutral ("12470Y/7200");
    otherwise three-wire ("11000"), with no neutral conductor along the feeder."""
    label: str

    @property
    def wye(self):
        return "Y/" in self.label

    @property
    def kv(self):
        return float(self.label.split("Y/")[0]) / 1e3


@dataclass(frozen=True)
class LV:
    """A service system. `split`: single-phase three-wire (two legs and a mid-point), else
    three-phase four-wire. `kv` is the line-to-line base that makes a leg / phase 1 pu."""
    label: str

    @property
    def split(self):
        return self.label in ("100/200", "120/240")

    @property
    def leg_kv(self):
        return {"100/200": 0.1, "120/240": 0.12}[self.label] if self.split else self.kv / SQ3

    @property
    def kv(self):
        if self.split:      # 0.208 for 120/240 V, as in the SMART-DS exports
            return {"100/200": 0.1732, "120/240": 0.208}[self.label]
        return float(self.label.split("/")[1]) / 1e3


MV_LEVELS = ("2400", "3000", "3300", "4160", "4160Y/2400", "4800", "5500", "6000", "6300", "6600", "6900", "8320Y/4800",
             "10000", "10500", "11000", "12000", "12000Y/6930", "12470Y/7200", "13200Y/7620", "13800", "13800Y/7970",
             "14400", "15000", "15800", "16000Y/9248", "20000", "22000", "22900Y/13200", "24940Y/14400", "34500",
             "34500Y/19920")
LV_LEVELS = ("100/200", "120/208", "120/240", "127/220", "220/380", "230/400", "240/415", "277/480", "347/600")
FREQUENCIES = (50, 60)

# Where the systems occur together: (Hz, primaries, main services, other three-phase
# services on the same feeders, volt-var curve). General knowledge of regional practice,
# used to choose combinations; not a survey. `--all-combinations` ignores it.
REGIONS = {
    "us": (60, "2400 4160 4160Y/2400 4800 6900 8320Y/4800 12000 12000Y/6930 12470Y/7200 13200Y/7620 13800 13800Y/7970 "
               "14400 16000Y/9248 22900Y/13200 24940Y/14400 34500 34500Y/19920", "120/240", "120/208 277/480", "ieee1547"),
    "us_commercial": (60, "4160 12470Y/7200 13200Y/7620 13800Y/7970 34500Y/19920", "120/208 277/480", "", "ieee1547"),
    "canada": (60, "4160Y/2400 8320Y/4800 12470Y/7200 13800Y/7970 24940Y/14400 34500Y/19920", "120/240", "120/208 347/600",
               "ieee1547"),
    "canada_commercial": (60, "4160Y/2400 12470Y/7200 24940Y/14400", "347/600", "120/208", "ieee1547"),
    "latin_america_60": (60, "13200Y/7620 13800 13800Y/7970 22900Y/13200 34500 34500Y/19920", "127/220 220/380", "",
                         "ieee1547"),
    "korea": (60, "6600 22900Y/13200", "220/380", "", "ieee1547"),
    "gulf_60": (60, "13800 34500", "127/220 230/400", "", "en50549"),
    "japan_east": (50, "3300 6600", "100/200", "", None),
    "japan_west": (60, "3300 6600", "100/200", "", None),
    "europe": (50, "3000 5500 6000 6300 10000 10500 11000 15000 15800 16000Y/9248 20000 22000", "230/400", "", "en50549"),
    "commonwealth": (50, "3300 6600 11000 22000", "230/400 240/415", "", "as4777"),
    "china_cis": (50, "3000 6000 6300 10000 10500 20000", "220/380", "", "en50549"),
    "turkey": (50, "6300 10500 15800 34500", "230/400", "", "en50549"),
    "southeast_asia": (50, "15000 20000 22000", "220/380 230/400", "", "en50549"),
    "latin_america_50": (50, "12000 13200Y/7620 13800 24940Y/14400 34500Y/19920", "220/380", "", "ieee1547"),
    "caribbean_50": (50, "12000Y/6930 13800Y/7970", "120/240", "220/380", "ieee1547"),
}
VOLT_VAR = {        # Q(V) curves: (V pu, Q pu of rating, + = injected)
    "ieee1547": ((0.92, 0.98, 1.02, 1.08), (0.44, 0.0, 0.0, -0.44)),
    "en50549": ((0.93, 0.97, 1.03, 1.07), (0.44, 0.0, 0.0, -0.44)),
    "as4777": ((0.90, 0.957, 1.043, 1.122), (0.44, 0.0, 0.0, -0.60)),
}


@dataclass(frozen=True)
class Spec:
    """What identifies a feeder; its name seeds everything drawn for it."""
    mv: str
    lv: str
    hz: int
    region: str = "any"
    number: int = 0

    @property
    def name(self):
        safe = lambda text: text.replace("Y/", "y").replace("/", "-")
        return f"syn_{self.hz}hz_{safe(self.mv)}_{safe(self.lv)}_{self.region}_{self.number:03d}"


def plan(per_combination=10, all_combinations=False):
    """Feeders to generate: every regional combination, or every MV x LV x Hz combination."""
    if all_combinations:
        combos = [(mv, lv, hz, "any") for hz in FREQUENCIES for mv in MV_LEVELS for lv in LV_LEVELS]
    else:
        combos = [(mv, lv, hz, region) for region, (hz, mvs, lvs, _, _) in REGIONS.items()
                  for mv in mvs.split() for lv in lvs.split()]
    return [Spec(mv, lv, hz, region, k) for mv, lv, hz, region in combos for k in range(per_combination)]


# ---------------------------------------------------------------- conductors and line matrices

# (name, ohm/km at operating temperature, GMR m, diameter m, ampacity A)
ACSR = (("acsr_4", 1.592, 0.001332, 0.00635, 140), ("acsr_1_0", 0.696, 0.001359, 0.01011, 230),
        ("acsr_4_0", 0.3679, 0.002481, 0.01430, 340), ("acsr_336", 0.1901, 0.007437, 0.01831, 530),
        ("acsr_556", 0.1155, 0.009540, 0.02355, 730))
METRIC = (("al_35", 0.95, 0.00328, 0.0081, 170), ("al_50", 0.67, 0.00389, 0.0096, 210), ("al_95", 0.345, 0.00550, 0.0136, 350),
          ("al_150", 0.219, 0.00692, 0.0171, 470), ("al_240", 0.135, 0.00885, 0.0219, 645))
XLPE = (("xlpe_50", 0.80, 0.00316, 0.0083, 170), ("xlpe_95", 0.405, 0.00441, 0.0116, 250), ("xlpe_150", 0.262, 0.0054, 0.0142, 315),
        ("xlpe_240", 0.160, 0.00692, 0.0182, 415), ("xlpe_400", 0.101, 0.00882, 0.0232, 530))
BUNDLED = (("abc_25", 1.32, 0.00222, 0.0061, 95), ("abc_50", 0.71, 0.00306, 0.0084, 140), ("abc_95", 0.355, 0.0044, 0.0121, 215),
           ("abc_150", 0.229, 0.0053, 0.0146, 280), ("abc_240", 0.142, 0.0069, 0.0190, 375))
EPS0 = 8.8541878128e-12
EARTH_OHM_M = 100.0


def carson(r, gmr, distance, hz):
    """Primitive series impedance (ohm/km) of parallel conductors with earth return (modified
    Carson equations). `distance`: centre distances in m (the diagonal is not used)."""
    distance = np.array(distance, float)
    np.fill_diagonal(distance, gmr)
    depth = 658.5 * np.sqrt(EARTH_OHM_M / hz)
    return np.diag(np.asarray(r, float)) + np.pi**2 * hz * 1e-4 + 4e-4j * np.pi * hz * np.log(depth / distance)


def kron(z, keep):
    """Fold every conductor after the first `keep` (continuously grounded) into them."""
    return z[:keep, :keep] - z[:keep, keep:] @ np.linalg.solve(z[keep:, keep:], z[keep:, :keep])


def overhead(conductor, xy, hz, neutral=None):
    """(ohm/km, uS/km) of bare overhead phase conductors at `xy` (m), with an optional
    multigrounded neutral as the last position."""
    wires = [conductor] * (len(xy) - (neutral is not None)) + ([neutral] if neutral else [])
    xy, phases = np.asarray(xy, float), len(xy) - (neutral is not None)
    gap = lambda other: np.hypot(*(xy[:, None] - other[None]).transpose(2, 0, 1))
    direct, image = gap(xy), gap(xy * [1, -1])
    z = carson([w[1] for w in wires], [w[2] for w in wires], direct, hz)
    np.fill_diagonal(direct, [w[3] / 2 for w in wires])
    potential = np.log(image / direct) / (2 * np.pi * EPS0)                # m/F
    if neutral:
        z, potential = kron(z, phases), kron(potential, phases)
    return z, 2 * np.pi * hz * np.linalg.inv(potential) * 1e9              # S/m -> uS/km


def screened_cable(conductor, kv, hz):
    """(ohm/km, uS/km) of three single-core XLPE cables in trefoil, screens bonded to earth."""
    _, r, gmr, diameter, _ = conductor
    core, insulation = diameter / 2, (2.5 + 0.17 * kv) * 1e-3
    screen, pitch = core + insulation + 1e-3, 2 * (core + insulation + 3.5e-3)
    distance = np.full((6, 6), pitch)
    distance[range(3), range(3, 6)] = distance[range(3, 6), range(3)] = screen
    z = kron(carson([r] * 3 + [0.95] * 3, [gmr] * 3 + [screen] * 3, distance, hz), 3)
    c = 2 * np.pi * EPS0 * 2.4 / np.log((core + insulation) / core)
    return z, np.eye(3) * 2 * np.pi * hz * c * 1e9


def bundled(conductor, cores, hz, fold_neutral, runs=1):
    """(ohm/km, uS/km) of an insulated low-voltage bundle, or of parallel `runs` of it; the last core
    is the neutral."""
    _, r, gmr, diameter, _ = conductor
    distance = np.full((cores, cores), diameter + 3.4e-3)
    if cores == 4:                                      # square lay: two diagonal pairs
        distance[[0, 2, 1, 3], [2, 0, 3, 1]] *= np.sqrt(2)
    z = carson([r] * cores, [gmr] * cores, distance, hz)
    z = (kron(z, cores - 1) if fold_neutral else z) / runs
    return z, np.zeros(z.shape)


# ---------------------------------------------------------------- tables

class Tables:
    """Rows of the network tables that `smartds.load_smartds` reads."""

    INDEX = {"bus": ["index", "phase"], "line": ["index", "circuit"], "trafo1ph": ["index", "bus", "circuit"],
             "asymmetric_load": ["index", "circuit"], "asymmetric_sgen": ["index", "circuit"],
             "asymmetric_shunt": ["index", "circuit"], "ext_grid_sequence": ["index", "sequence"],
             "switch": ["index", "circuit"]}
    EMPTY = {"asymmetric_sgen": ["bus", "from_phase", "to_phase", "p_mw", "q_mvar", "sn_mva", "scaling", "in_service"],
             "asymmetric_shunt": ["bus", "from_phase", "to_phase", "p_mw", "q_mvar", "control_mode", "closed",
                                  "v_threshold_on", "v_threshold_off", "max_q_mvar", "max_p_mw", "in_service"],
             "switch": ["bus", "phase", "element", "et", "type", "closed", "name", "r_ohm"]}

    def __init__(self, hz):
        self.hz, self.rows, self.count = hz, {name: [] for name in self.INDEX}, Counter()
        self.matrix, self.controllers, self.xy = {}, [], []

    def next(self, table):
        self.count[table] += 1
        return self.count[table] - 1

    def bus(self, name, kv, phases, xy, neutral=None):
        """`neutral`: None (no such conductor), "floating", or its grounding impedance (ohm)."""
        index = self.next("bus")
        self.xy.append((index, *map(float, xy)))
        for phase in (*(() if neutral is None else (0,)), *phases):
            grounded = phase == 0 and neutral != "floating"
            z = complex(neutral) if grounded else complex(np.nan, np.nan)
            self.rows["bus"].append({"index": index, "phase": phase, "name": name, "vn_kv": kv, "grounded": grounded,
                                     "grounding_r_ohm": z.real, "grounding_x_ohm": z.imag, "in_service": True,
                                     "type": "b", "zone": None})
        return index

    def line(self, a, b, phases, kind, matrices, km, ampacity, name):
        kind = f"{kind}_{len(phases)}c_{self.hz}hz"
        if kind not in self.matrix:
            z, y = matrices()
            self.matrix[kind] = {"max_i_ka": [ampacity / 1e3] * len(z)} | {
                f"{key}_{i + 1}_{unit}_per_km": [float(v) for v in values[i]] for i in range(len(z))
                for key, unit, values in (("r", "ohm", z.real), ("x", "ohm", z.imag), ("g", "us", 0 * y), ("b", "us", y))}
        index = self.next("line")
        self.rows["line"] += [{"index": index, "circuit": c, "name": name, "std_type": kind, "model_type": "matrix",
                               "from_bus": a, "from_phase": p, "to_bus": b, "to_phase": p, "length_km": float(km),
                               "type": None, "in_service": True, "max_i_ka": ampacity / 1e3} for c, p in enumerate(phases)]

    def transformer(self, name, units, taps=None):
        """`units`: per single-phase unit its windings (bus, from, to, rated kV, MVA, r %, x %,
        iron loss kW, no-load current %). `taps`: per bus the tap columns of its windings."""
        index = self.next("trafo1ph")
        for circuit, windings in enumerate(units):
            for bus, a, b, kv, mva, r, x, iron, i0 in windings:
                tap = {"tap_neutral": 0, "tap_min": 0, "tap_max": 0, "tap_step_percent": 0.0, "tap_pos": 0} | (taps or {}).get(bus, {})
                self.rows["trafo1ph"].append({
                    "index": index, "bus": bus, "circuit": circuit, "name": name, "from_phase": a, "to_phase": b, "vn_kv": kv,
                    "sn_mva": mva, "vk_percent": float(np.hypot(r, x)), "vkr_percent": r, "pfe_kw": iron, "i0_percent": i0,
                    **tap, "in_service": True, "tap_side": "lv" if tap["tap_max"] == 0 else "hv", "tap_step_degree": 0.0})
        return index

    def circuits(self, table, name, bus, parts, kind, **extra):
        """One load / generator with a circuit per (from phase, to phase, MW, MVAr, MVA)."""
        index = self.next(table)
        self.rows[table] += [{"index": index, "circuit": c, "name": name, "bus": bus, "from_phase": a, "to_phase": b,
                              "p_mw": float(p), "q_mvar": float(q), "sn_mva": float(s), "scaling": 1.0, "in_service": True,
                              "type": kind, **extra} for c, (a, b, p, q, s) in enumerate(parts)]
        return [(index, c) for c in range(len(parts))]

    def net(self):
        frames = {}
        for name, index in self.INDEX.items():
            rows = self.rows[name]
            frames[name] = pd.DataFrame(rows).set_index(index) if rows else pd.DataFrame(columns=self.EMPTY[name])
        source = ["name", "bus", "from_phase", "to_phase", "vm_pu", "va_degree", "r_ohm", "x_ohm", "in_service"]
        return {**frames, "ext_grid": pd.DataFrame(columns=source),
                "controller": pd.DataFrame({"object": pd.Series(self.controllers, dtype=object), "in_service": True}),
                "std_types": {"matrix": self.matrix, "sequence": {}}, "sn_mva": SN_MVA, "f_hz": float(self.hz),
                "bus_geo": pd.DataFrame(self.xy, columns=["index", "x", "y"]).set_index("index")}


# ---------------------------------------------------------------- topology

def grow_tree(xy, balance):
    """Radial network over points (0 = root) along streets (rectilinear distance). Prim's
    algorithm with cost = distance + balance x path length: 0 gives the shortest network,
    1 the shortest paths. Returns (parent, length to the parent, order from the root)."""
    n = len(xy)
    distance = np.abs(xy[:, None] - xy[None]).sum(2)
    parent, path, order = np.zeros(n, int), np.zeros(n), [0]
    cost, left = distance[0].copy(), np.ones(n, bool)
    left[0] = False
    while left.any():
        j = int(np.flatnonzero(left)[np.argmin(cost[left])])
        left[j] = False
        path[j] = path[parent[j]] + distance[j, parent[j]]
        order.append(j)
        through = distance[j] + balance * path[j]
        better = left & (through < cost)
        cost[better], parent[better] = through[better], j
    return parent, distance[np.arange(n), parent], order


def downstream(parent, order, values):
    total = np.array(values, float)
    for j in order[:0:-1]:
        total[parent[j]] += total[j]
    return total


def size_lines(parent, order, length, mva, phases, kv, table, margin):
    """Conductor per section and the largest voltage drop (pu) at the end of a path. A section
    takes the smallest conductor that carries `margin` x its current, in parallel runs when
    the largest is not enough. The drop is the sum of S |z| L / V^2, per phase. `phases`:
    how many phases share the load of each section (less than its conductors when the load
    is unbalanced). Returns (amperes, index in `table`, parallel runs, drop)."""
    flow = downstream(parent, order, mva)
    amps = margin * flow / phases / (kv / SQ3) * 1e3
    pick = np.minimum((amps[:, None] > [wire[4] for wire in table]).sum(1), len(table) - 1)
    runs, drop = np.ceil(amps / table[-1][4]).clip(1).astype(int), np.zeros(len(parent))
    for j in order[1:]:
        z = np.hypot(table[pick[j]][1], 0.35) / runs[j]
        drop[j] = drop[parent[j]] + flow[j] / phases[j] * z * length[j] / (kv**2 / 3)
    return amps, pick, runs, drop.max()


def scatter(rng, n):
    """`n` points around the root: a few clusters of customers along one main direction."""
    centres = np.column_stack([rng.uniform(0.1, 1, max(1, n // 8)), rng.normal(0, 0.3, max(1, n // 8))])
    points = centres[rng.integers(len(centres), size=n)] + rng.normal(0, rng.uniform(0.05, 0.2), (n, 2))
    return np.vstack([[0, 0], np.round(points / 0.02) * 0.02 + rng.normal(0, 1e-3, (n, 2))])


# ---------------------------------------------------------------- the feeder

POLE_KVA = (10, 15, 25, 37.5, 50, 75, 100, 167)
AREA_KVA = (50, 100, 160, 250, 400, 630, 1000, 1600)


REGULATED_MAX = 12     # distribution transformers with an on-load tap changer (+-4 x 2.5 %) per feeder
SINGLE_PHASE_MAX = 0.02    # MVA; a larger load on a three-phase service uses all three phases


class _Feeder:
    def __init__(self, spec, rng, taps, load_scale, length_scale):
        """`taps`: random stream of the regulated distribution transformers, apart from `rng`."""
        self.spec, self.rng, self.taps, self.load_scale, self.length_scale = spec, rng, taps, load_scale, length_scale
        self.regulated_share, self.regulated = float(self.taps.choice([0, 0.3, 1], p=[0.5, 0.3, 0.2])), 0
        self.mv, self.lv, self.t = MV(spec.mv), LV(spec.lv), Tables(spec.hz)
        _, _, _, others, self.curve = REGIONS.get(spec.region, (0, "", "", "", "en50549" if spec.hz == 50 else "ieee1547"))
        self.others = [LV(label) for label in others.split()]
        # Pole-mounted single-phase units (split service, or single-phase laterals of a four-wire
        # system) against few large three-phase stations with long low-voltage feeders.
        self.style = "pole" if self.lv.split else "mixed" if self.mv.wye else "area"
        north_american = self.lv.split or self.mv.wye or spec.hz == 60
        self.wires = ACSR if north_american else METRIC
        self.cable_share = float(rng.choice([0, 0.3, 1], p=[0.5, 0.3, 0.2] if self.style != "area" else [0.35, 0.3, 0.35]))
        self.earthing = "multigrounded" if self.lv.split or north_american else str(
            rng.choice(["multigrounded", "tn-c-s", "tt"], p=[0.3, 0.45, 0.25]))
        self.lead = 11 if spec.hz == 50 else 1               # Dyn11 (IEC practice) or Dyn1 (North American)
        self.pv_share = float(rng.choice([0, 0.1, 0.25, 0.5], p=[0.25, 0.3, 0.3, 0.15]))
        self.volt_var = self.curve is not None and rng.random() < 0.75
        self.balance = rng.uniform(1.5, 10)                  # Dirichlet concentration of the phase split

    # -- layout

    def build(self):
        rng = self.rng
        budget = np.exp(rng.uniform(np.log(200), np.log(2500)))          # terminals
        per_station = {"pole": 14, "mixed": 25, "area": 55}[self.style]
        n = int(np.clip(budget / per_station, 6, 110))
        xy = scatter(rng, n)
        parent, length, order = grow_tree(xy, rng.uniform(0.1, 0.7))
        stations = self.stations(n)
        demand = np.array([0.0] + [s["mva"] * s["use"] for s in stations])
        limit = 0.55 * XLPE[-1][4] * SQ3 * self.mv.kv / 1e3              # stay inside the largest cable
        if demand.sum() > limit:
            for s in stations:
                s["use"] *= limit / demand.sum()
            demand *= limit / demand.sum()
        phases = self.phase_plan(parent, order, demand, stations)
        cable = (rng.random(n + 1) < self.cable_share) & (np.array([len(p) for p in phases]) == 3)
        sharing = np.array([{3: 2.4, 2: 1.7, 1: 1.0}[len(p)] for p in phases])
        amps, pick, _, drop = size_lines(parent, order, length, demand, sharing, self.mv.kv, self.wires, rng.uniform(1.1, 2))
        target = rng.uniform(0.003, 0.03)                                # voltage drop at the saved operating point
        longest = rng.uniform(4, 80) / length[1:].sum()                  # route length, km
        km = np.maximum(length * min(target / max(drop, 1e-9), longest), 0.02) * self.length_scale
        self.demand, self.km, self.charging = demand.sum(), km, 0.0
        # Lines first (as closures): the neutral impedance of a compensated system depends on them.
        sections = [self.section(phases[j], amps[j], pick[j], cable[j], km[j]) for j in order[1:]]
        root = self.substation(xy[0])
        buses, place = {0: root}, xy * km.sum() / length.sum()           # km
        for j, (kind, matrices, ampacity) in zip(order[1:], sections):
            buses[j] = self.t.bus(f"mv_{j}", self.mv.kv, phases[j], place[j], 0 if self.mv.wye else None)
            start = buses[parent[j]]
            if rng.random() < 0.08:                                      # closed sectionaliser at the supply end
                start = self.switch(start, phases[j], place[parent[j]], j)
            self.t.line(start, buses[j], phases[j], kind, matrices, km[j], ampacity, f"mv_line_{j}")
        for j, station in enumerate(stations, 1):
            self.station(buses[j], phases[j], station, place[j], j)
        if self.mv.wye and rng.random() < 0.5:
            self.capacitors([buses[j] for j in order[len(order) // 4:] if len(phases[j]) == 3])
        return self.t.net()

    def stations(self, n):
        """Transformer rating, loading and service of every primary node."""
        rng, out = self.rng, []
        for _ in range(n):
            service = self.lv
            if self.others and rng.random() < 0.2:
                service = self.others[rng.integers(len(self.others))]
            large = self.style == "area" or not service.split and (service is not self.lv or rng.random() < 0.35)
            kva = rng.choice(AREA_KVA, p=np.array([2, 3, 4, 5, 6, 5, 2, 1]) / 28) if large else \
                rng.choice(POLE_KVA, p=np.array([1, 2, 5, 4, 5, 3, 2, 1]) / 23)
            out.append({"service": service, "three_phase": large, "mva": kva / 1e3, "use": rng.uniform(0.12, 0.6)})
        return out

    def phase_plan(self, parent, order, demand, stations):
        """Phases of the section that ends at each node: three on the trunk and on the way to
        three-phase stations, one (four-wire) or two (three-wire) on light laterals."""
        rng, n = self.rng, len(parent)
        if self.style == "area":
            return [(1, 2, 3)] * n
        full = downstream(parent, order, [0] + [s["three_phase"] for s in stations]) > 0
        flow = downstream(parent, order, demand)
        light = rng.uniform(0.08, 0.3) * flow[0]
        choices = [(1,), (2,), (3,)] if self.mv.wye else [(1, 2), (2, 3), (1, 3)]
        phases, load = [(1, 2, 3)] * n, np.zeros(3)
        for j in order[1:]:
            if len(phases[parent[j]]) < 3:
                phases[j] = phases[parent[j]]
            elif not full[j] and (flow[j] < light or rng.random() < 0.2):
                # Mostly the least loaded phase, sometimes any: real feeders are not perfectly balanced.
                best = min(choices, key=lambda c: sum(load[p - 1] for p in c))
                phases[j] = best if rng.random() < 0.8 else choices[rng.integers(3)]
                for p in phases[j]:
                    load[p - 1] += flow[j] / len(phases[j])
        return phases

    def section(self, phases, amps, size, cable, km):
        """(type name, function that returns its matrices, ampacity) of a primary section."""
        hz, kv = self.spec.hz, self.mv.kv
        if cable:
            wire = next((w for w in XLPE if w[4] >= amps), XLPE[-1])
            y = screened_cable(wire, kv, hz)[1]
            self.charging += y[0, 0] * km
            return f"{wire[0]}_{kv:g}kv", lambda: screened_cable(wire, kv, hz), wire[4]
        wire = self.wires[size]
        gap, height = 0.6 + 0.02 * kv, 9.0
        spots = {3: [(-gap, height), (0.0, height + 0.35), (gap, height)], 2: [(-gap, height), (gap, height)],
                 1: [(0.0, height)]}[len(phases)]
        neutral = self.wires[min(size, 2)] if self.mv.wye else None
        spots = spots + [(0.1, height - 1.3)] if neutral else spots
        self.charging += 1.7 * hz / 50 * km                              # zero-sequence uS/km of an overhead line
        return f"{wire[0]}_{'4w' if neutral else '3w'}_{kv:g}kv", lambda: overhead(wire, spots, hz, neutral), wire[4]

    # -- equipment

    def neutral_impedance(self):
        """How the primary neutral is earthed at the substation: (scheme, ohm)."""
        if self.mv.wye:
            return "solid", 0j
        rng, w = self.rng, 2 * np.pi * self.spec.hz
        scheme = str(rng.choice(["isolated", "resonant", "resistance", "solid"], p=[0.3, 0.25, 0.3, 0.15]))
        if scheme == "solid":
            return scheme, 0j
        if scheme == "resistance":
            return scheme, complex(self.mv.kv / SQ3 * 1e3 / rng.uniform(300, 1000))
        # The other feeders of the busbar close the zero-sequence circuit through their capacitance.
        capacitance = max(np.exp(rng.uniform(np.log(1e-6), np.log(2e-5))), 5 * self.charging * 1e-6 / w)
        y = 3j * w * capacitance
        if scheme == "resonant":                                         # coil, 5-15 % over-compensated, and its losses
            y *= -rng.uniform(0.30, 0.45) - 0.05j
        return scheme, 1 / y

    def substation(self, xy):
        """Source and primary busbar. Half of the feeders have the HV/MV transformer with its
        on-load tap changer; the others a Thevenin source at the busbar, as in SMART-DS."""
        rng, t, kv = self.rng, self.t, self.mv.kv
        scheme, zn = self.neutral_impedance()
        self.neutral, self.oltc = scheme, bool(rng.random() < 0.5)
        turn = np.exp(1j * np.arctan(rng.uniform(8, 20)))
        needed = 1.4 * self.demand * rng.uniform(1, 4)                   # the busbar feeds other feeders too
        rating = next((s for s in (2.5, 5, 10, 16, 25, 40, 63) if s > needed), 63)

        def source(bus, z1, z0, vm):
            for k, (vm_pu, z) in enumerate(((0.0, z0), (vm, z1), (0.0, z1))):
                t.rows["ext_grid_sequence"].append({
                    "index": 0, "sequence": k, "name": "source", "bus": bus, "from_phase": k + 1, "to_phase": 0, "vm_pu": vm_pu,
                    "va_degree": 0.0, "r_ohm": z.real, "x_ohm": z.imag, "in_service": True})

        if not self.oltc:
            z1 = kv**2 / rating * rng.uniform(0.08, 0.12) * turn
            bus = t.bus("substation", kv, (1, 2, 3), xy, 0 if self.mv.wye else None)
            source(bus, z1, 0.9 * z1 + 3 * zn, rng.uniform(1.0, 1.04))
            return bus
        hv = float(rng.choice([33, 66] if kv < 12 else [110, 132] if kv > 16 or self.spec.hz == 50 else [69, 115, 138]))
        high = t.bus("source_hv", hv, (1, 2, 3), xy, 0)
        z1 = hv**2 / np.exp(rng.uniform(np.log(500), np.log(5000))) * turn
        source(high, z1, 1.5 * z1, rng.uniform(0.98, 1.04))
        bus = t.bus("substation", kv, (1, 2, 3), xy, zn)
        x, r, unit = rng.uniform(8, 12), rng.uniform(0.35, 0.7), rating / 3
        pairs = ((1, 2), (2, 3), (3, 1)) if self.lead == 11 else ((1, 3), (2, 1), (3, 2))
        steps, step = ((16, 0.625), (8, 1.25), (9, 1.67))[rng.integers(3)]
        tap = {bus: {"tap_min": -steps, "tap_max": steps, "tap_step_percent": step}}
        index = t.transformer("substation_transformer", [
            [(high, *pair, hv, unit, r / 2, x / 2, 0.4 * unit, 0.1), (bus, p, 0, kv / SQ3, unit, r / 2, x / 2, 0.0, 0.0)]
            for p, pair in enumerate(pairs, 1)], tap)
        centre, half = rng.uniform(1.0, 1.035), step / 100 * rng.uniform(0.7, 1.2)     # a band wider than one step
        self.regulate(index, bus, centre, half)
        return bus

    def regulate(self, index, bus, centre, half):
        """Three-phase on-load tap changer that holds the secondary busbar within its band."""
        self.t.controllers.append(SimpleNamespace(
            trafo_top_level_index=index, tap_side_bus=bus, tap_phases=np.array([1, 2, 3]), side="lv", mode="gang",
            phasemode="gang", vm_lower_pu=np.full(3, centre - half), vm_upper_pu=np.full(3, centre + half), tap_side_coeff=-1,
            tap_sign=np.ones(3), R_comp=0.0, X_comp=0.0, control_by_tap_side_voltage=False))

    def switch(self, bus, phases, xy, j):
        t, other = self.t, self.t.bus(f"mv_{j}_switch", self.mv.kv, phases, xy, 0 if self.mv.wye else None)
        index = t.next("switch")
        t.rows["switch"] += [{"index": index, "circuit": c, "bus": bus, "phase": p, "element": other, "et": "b", "type": "LBS",
                              "closed": True, "name": f"switch_{j}", "r_ohm": 1e-4} for c, p in enumerate(phases)]
        return other

    def capacitors(self, buses):
        rng, t = self.rng, self.t
        for bus in rng.permutation(buses)[: rng.integers(1, 3)]:
            size = max(round(float(self.demand * rng.uniform(0.08, 0.25) / 3), 3), 0.005)
            index, closed = t.next("asymmetric_shunt"), bool(rng.random() < 0.5)
            on, off = rng.uniform(0.97, 1.0), rng.uniform(1.03, 1.05)
            t.rows["asymmetric_shunt"] += [{
                "index": index, "circuit": c, "name": f"capacitor_{index}", "bus": int(bus), "from_phase": c + 1, "to_phase": 0,
                "p_mw": 0.0, "q_mvar": size * closed, "control_mode": "switched", "closed": closed, "v_threshold_on": on,
                "v_threshold_off": off, "max_q_mvar": size, "max_p_mw": 0.0, "vn_kv": self.mv.kv / SQ3, "in_service": True}
                for c in range(3)]
            t.controllers.append(SimpleNamespace(shunt_indices=[(index, c) for c in range(3)],
                                                 bus_indices=[(int(bus), p) for p in (1, 2, 3)]))

    def station(self, mv_bus, phases, station, xy, j):
        """Distribution transformer j with the network and customers behind it."""
        rng, t, lv, mva = self.rng, self.t, station["service"], station["mva"]
        kv, kva, iron = self.mv.kv, 1e3 * mva, 1.6 * mva**0.75                    # kW
        r = np.clip(1.6 * (0.05 / mva) ** 0.22, 0.6, 2.2)
        x = np.sqrt(max((4.0 if kva <= 630 else 6.0) ** 2 - r**2, 1)) if station["three_phase"] else rng.uniform(1.4, 3)
        tap = {mv_bus: {"tap_min": -2, "tap_max": 2, "tap_step_percent": 2.5, "tap_pos": int(rng.choice([-1, 0, 1], p=[0.35, 0.6, 0.05]))}}
        earthing = "multigrounded" if lv.split else self.earthing
        star = 0 if earthing == "multigrounded" or rng.random() < 0.5 else rng.uniform(1, 5)
        name = f"lv_{j}"
        if station["three_phase"]:
            regulate = self.regulated < REGULATED_MAX and self.taps.random() < self.regulated_share
            bus = t.bus(name, lv.kv, (1, 2, 3), xy, star)
            wye = self.mv.wye and rng.random() < 0.6
            pairs = ((1, 0), (2, 0), (3, 0)) if wye else ((1, 2), (2, 3), (3, 1)) if self.lead == 11 else ((1, 3), (2, 1), (3, 2))
            if regulate:
                tap = {bus: {"tap_min": -4, "tap_max": 4, "tap_step_percent": 2.5}}
            index = t.transformer(f"transformer_{j}", [
                [(mv_bus, *pair, kv / SQ3 if wye else kv, mva / 3, r / 2, x / 2, iron / 3, 0.4),
                 (bus, p, 0, lv.kv / SQ3, mva / 3, r / 2, x / 2, 0.0, 0.0)] for p, pair in enumerate(pairs, 1)], tap)
            if regulate:
                self.regulate(index, bus, self.taps.uniform(1.0, 1.025), 0.025 * self.taps.uniform(0.7, 1.2))
                self.regulated += 1
            legs = (1, 2, 3)
        else:
            if len(phases) == 3:                               # single-phase unit on a three-phase section
                p = int(rng.integers(3)) + 1
                phases = (p,) if self.mv.wye else (p, p % 3 + 1)
            primary = (mv_bus, phases[0], 0, kv / SQ3) if self.mv.wye else (mv_bus, *phases, kv)
            legs = (1, 2) if lv.split else (phases[0],)
            bus = t.bus(name, lv.kv, legs, xy, star)
            # Split winding: 0.5 R + j0.8 X on the primary and R + j0.4 X on each half.
            windings = [(bus, 1, 0, lv.leg_kv, mva, r, 0.4 * x, 0.0, 0.0), (bus, 0, 2, lv.leg_kv, mva, r, 0.4 * x, 0.0, 0.0),
                        (*primary, mva, r / 2, 0.8 * x, iron, 0.5)] if lv.split else \
                [(*primary, mva, r / 2, x / 2, iron, 0.5), (bus, legs[0], 0, lv.kv / SQ3, mva, r / 2, x / 2, 0.0, 0.0)]
            t.transformer(f"transformer_{j}", [windings], tap)
        self.low_voltage(bus, legs, station, lv, earthing, xy, j)

    def low_voltage(self, bus, legs, station, lv, earthing, xy, j):
        """Customers behind a transformer. Each has a service line of its own from the
        transformer to a bus with its load and, for some, PV; no customer is fed through
        another. Some transformers serve a single aggregated load instead."""
        rng, t, hz = self.rng, self.t, self.spec.hz
        commercial = lv.label in ("120/208", "277/480", "347/600")
        demand = station["mva"] * station["use"]
        lumped = commercial and rng.random() < 0.5 or rng.random() < 0.15
        n = 1 if lumped else int(rng.integers(1, 5) if commercial or not station["three_phase"] else rng.integers(4, 16))
        mva = rng.dirichlet(np.full(n, 3.0)) * demand
        splits = [self.phase_split(legs, m, commercial) for m in mva]
        pv = np.where(rng.random(n) < self.pv_share, np.clip(mva * rng.uniform(0.5, 2.5, n), 0.002, 0.5), 0)
        # Service lines in all directions, along a street grid (rectilinear length).
        angle = 2 * np.pi * (np.arange(n) + rng.uniform(0.2, 0.8, n)) / n + rng.uniform(0, 2 * np.pi)
        ray = np.column_stack([np.cos(angle), np.sin(angle)])
        ray /= np.abs(ray).sum(1, keepdims=True)
        length = rng.uniform(0.25, 1, n)
        # Sized for the most loaded phase, or for the PV rating when that is larger.
        worst = np.maximum([m * max(split) for m, split in zip(mva, splits)], pv / len(legs))
        _, pick, runs, drop = size_lines(np.zeros(n + 1, int), np.arange(n + 1), np.r_[0, length], np.r_[0, worst],
                                         np.ones(n + 1), lv.kv, BUNDLED, rng.uniform(1.1, 2))
        reach = (0.005, 0.03) if lumped else (0.05, 0.6) if station["three_phase"] else (0.02, 0.12)       # km
        km = length * min(rng.uniform(0.003, 0.025) / max(drop, 1e-9), rng.uniform(*reach) / length.max())
        km = np.maximum(km, 0.004) * self.length_scale
        folded = earthing == "multigrounded"
        for k in range(n):
            ground = 0 if folded else "floating" if earthing == "tt" or rng.random() < 0.4 else rng.uniform(5, 50)
            end = t.bus(f"lv_{j}_{k + 1}", lv.kv, legs, xy + km[k] * ray[k], ground)
            wire, parallel = BUNDLED[pick[k + 1]], runs[k + 1]
            t.line(bus, end, legs if folded else (*legs, 0), f"{parallel}x{wire[0]}_{'folded' if folded else 'neutral'}",
                   lambda: bundled(wire, len(legs) + 1, hz, folded, parallel), km[k], wire[4] * parallel, f"lv_line_{j}_{k + 1}")
            self.customer(end, legs, mva[k], splits[k], pv[k], lv, f"{j}_{k + 1}", commercial)

    def phase_split(self, legs, mva, commercial):
        """Share of a customer's load on each leg. Small ones are often on a single phase."""
        rng = self.rng
        if len(legs) == 3 and not commercial and mva <= SINGLE_PHASE_MAX and rng.random() < 0.4:
            return np.eye(3)[rng.integers(3)]
        return rng.dirichlet(np.full(len(legs), self.balance))

    def customer(self, bus, legs, mva, split, pv, lv, name, commercial):
        """Constant-PQ demand of a service bus and, if `pv` > 0 (MVA), PV with or without volt-var."""
        rng, t = self.rng, self.t
        mva = mva * self.load_scale
        angle = np.arccos(rng.uniform(0.85, 0.95) if commercial else rng.uniform(0.92, 0.995))
        parts = [(leg, 0, mva * s * np.cos(angle), mva * s * np.sin(angle), mva * s) for leg, s in zip(legs, split) if s > 1e-3]
        if lv.split and rng.random() < 0.4:                    # appliances between the two legs
            across = rng.uniform(0.2, 0.6)
            parts = [(a, b, *(np.array(v) * (1 - across))) for a, b, *v in parts]
            parts.append((1, 2, *(across * mva * np.array([np.cos(angle), np.sin(angle), 1]))))
        t.circuits("asymmetric_load", f"load_{name}", bus, parts, "commercial" if commercial else "residential")
        if not pv:
            return
        rating = float(pv) * self.load_scale / len(legs)
        keys = t.circuits("asymmetric_sgen", f"pv_{name}", bus,
                          [(leg, 0, rating * rng.uniform(0.3, 0.5), 0.0, rating) for leg in legs], "PV")
        if self.volt_var:
            volts, reactive = VOLT_VAR[self.curve]
            t.controllers.append(SimpleNamespace(
                element="asymmetric_sgen", element_index=keys, saturate_sn_mva=np.full(len(keys), rating),
                q_model=SimpleNamespace(qv_curve=SimpleNamespace(vm_points_pu=list(volts), q_points_pu=list(reactive)))))


def synthesize(spec, attempt=0, load_scale=1.0, length_scale=1.0):
    """Network tables of one feeder. The scales relax the same feeder: equipment is sized for
    the unscaled demand, so they change only load and PV powers and line lengths."""
    seed = int(hashlib.sha256(spec.name.encode()).hexdigest()[:8], 16)
    feeder = _Feeder(spec, np.random.default_rng([SEED, seed, attempt]), np.random.default_rng([SEED, seed, attempt, 1]),
                     load_scale, length_scale)
    net = feeder.build()
    net["synthetic"] = {
        "network": spec.name, "mv": spec.mv, "mv_kv": feeder.mv.kv, "mv_wires": 4 if feeder.mv.wye else 3, "lv": spec.lv,
        "hz": spec.hz, "region": spec.region, "style": feeder.style, "mv_neutral": feeder.neutral, "lv_earthing": feeder.earthing,
        "substation_oltc": feeder.oltc, "regulated_transformers": feeder.regulated, "load_mva": round(float(feeder.demand * load_scale), 4), "mv_km": round(float(feeder.km[1:].sum()), 3)}
    return net


# ---------------------------------------------------------------- stage 2: the smallest relaxation that solves

RELAXATION = ((1.0, 1.0), (0.8, 1.0), (0.8, 0.7), (0.6, 0.5), (0.4, 0.35))       # (load, line length)
VOLTAGE_LIMITS = (0.90, 1.10)                                                   # pu, energised phase terminals
ATTEMPTS = 4


def solve_cold(net):
    """Strict check of the saved operating point: the exact power flow converges from
    no-load, every control comes to rest, and the voltages are operable. Returns
    (problem or None, control state at rest, feeder, lowest and highest voltage)."""
    feeder = load_smartds(net, "check")
    out = settle(feeder, feeder.baseline_powers, feeder.baseline_source)
    if not out.converged:
        return "diverged", out.state, feeder, (np.nan, np.nan)
    if not out.settled:
        return "controls cycle", out.state, feeder, (np.nan, np.nan)
    vm = np.abs(out.voltage[feeder.monitored])
    span = float(vm.min()), float(vm.max())
    return None if VOLTAGE_LIMITS[0] <= span[0] and span[1] <= VOLTAGE_LIMITS[1] else "voltage limits", out.state, feeder, span


def save_state(net, feeder, state):
    """Write a control state to the tables as the saved one."""
    table = net["trafo1ph"]
    for key, tap in zip(map(tuple, feeder.reg_row), state.tap):
        table.loc[table.index == key, "tap_pos"] = int(tap)
    for row, closed in zip(feeder.cap_row, state.cap):
        bank = net["asymmetric_shunt"].index.get_level_values(0) == row
        net["asymmetric_shunt"].loc[bank, "closed"] = bool(closed)
        net["asymmetric_shunt"].loc[bank, "q_mvar"] = net["asymmetric_shunt"].loc[bank, "max_q_mvar"] * float(closed)


def generate(spec, out_dir):
    """Synthesise one feeder, relax it as little as needed, and write `<name>.pkl`."""
    problems = []
    for attempt in range(ATTEMPTS):
        for level, (load, length) in enumerate(RELAXATION):
            net = synthesize(spec, attempt, load, length)
            problem, state, feeder, span = solve_cold(net)
            if problem:
                problems.append(f"{attempt}/L{level}: {problem}")
                continue
            save_state(net, feeder, state)
            net["synthetic"] |= {
                "relaxation": level, "attempt": attempt, "terminals": feeder.n, "loads": int(feeder.inj_is_load.sum()),
                "generators": int((~feeder.inj_is_load).sum()), "volt_var": len(feeder.ctl_a), "regulator_units": len(feeder.reg_tap0),
                "banks": len(feeder.cap_state0), "vm_min": round(span[0], 4), "vm_max": round(span[1], 4)}
            path = Path(out_dir) / f"{spec.name}.pkl"
            tmp = path.with_suffix(".tmp")
            export_network(net, tmp, keep=("bus_geo", "synthetic"))
            tmp.replace(path)
            return {**net["synthetic"], "status": "ok"}
    return {"network": spec.name, "mv": spec.mv, "lv": spec.lv, "hz": spec.hz, "region": spec.region, "status": "failed",
            "problem": "; ".join(problems)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="networks/synthetic")
    ap.add_argument("--per-combination", type=int, default=10, help="feeders per MV / LV / Hz / region combination")
    ap.add_argument("--all-combinations", action="store_true",
                    help="every MV x LV x Hz combination instead of those that occur in practice")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args(argv)
    if min(args.per_combination, args.workers) < 1:
        ap.error("workers and feeders per combination must be positive")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    specs = plan(args.per_combination, args.all_combinations)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with ProcessPoolExecutor(args.workers) as pool:
        records = list(pool.map(generate, specs, [str(out)] * len(specs), chunksize=4))
    done, failed = ([r for r in records if (r["status"] == "ok") == ok] for ok in (True, False))
    if done:
        with (out / "index.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, list(done[0]))
            writer.writeheader()
            writer.writerows(done)
    summary = {"feeders": len(done), "failed": failed, "terminals": sum(r["terminals"] for r in done),
               **{key: dict(sorted(Counter(r[key] for r in done).items(), key=lambda kv: str(kv[0])))
                  for key in ("mv", "lv", "hz", "relaxation", "mv_neutral", "style")}}
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
