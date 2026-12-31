"""MATPOWER cases (``.m``, ``.mat``) and, through :func:`from_matrices`, any balanced case.

Balanced cases hold one phase only: loads and generators are split equally over the phases,
and the zero-sequence impedances, which are not in the file, are set to the
positive-sequence ones. 3PHUPFFM has no voltage-controlled generators, so those are fixed at
the power that a balanced power flow of the case gives them.

Case files are MATLAB code. The reader interprets the part of MATLAB that they use: matrices,
``idx_bus`` constants, arithmetic, indexed assignment and ``if`` blocks with a known condition.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import loadmat
from scipy.sparse.csgraph import breadth_first_order, connected_components
from scipy.sparse.linalg import spsolve

from .builder import IDEAL_VK_PERCENT, PLAUSIBLE_PU, Builder, ConversionError, listing, warn

# Column positions of the MATPOWER matrices, as far as they are used here.
BUS_I, BUS_TYPE, PD, QD, GS, BS, _, VM, VA, BASE_KV = range(10)
GEN_BUS, PG, QG, _, _, VG, _, GEN_STATUS = range(8)
F_BUS, T_BUS, BR_R, BR_X, BR_B, RATE_A, _, _, TAP, SHIFT, BR_STATUS = range(11)
BUS_COLS, GEN_COLS, BRANCH_COLS, DCLINE_COLS = 10, 8, 11, 17
PQ, PV, REF, NONE = 1, 2, 3, 4

_EQUIPMENT = {"busdc", "convdc", "branchdc", "storage", "ne_branch", "switch", "hvdc", "load", "shunt",
              # the three-phase tables of MATPOWER 8
              "bus3p", "line3p", "xfmr3p", "shunt3p", "load3p", "gen3p", "lc", "buslink"}
_WITHOUT_EFFECT = {"version", "baseMVA", "bus", "gen", "branch", "dcline", "gencost", "dclinecost", "areas", "bus_name",
                   "gentype", "genfuel", "order", "case_name", "name", "et", "success", "iterations", "f"}
_ABC = np.array([0, -2 * np.pi / 3, 2 * np.pi / 3])


def from_matpower(path, frequency=60.0, base_kv=None):
    """Convert a MATPOWER case.

    ``frequency`` only sets how charging is expressed (MATPOWER stores no frequency).
    ``base_kv`` is used for buses whose BASE_KV is zero.
    """
    path = Path(path)
    case = _read_mat(path) if path.suffix.lower() == ".mat" else read_case(_text(path))
    if not {"baseMVA", "bus", "gen", "branch"} <= set(case.fields):
        raise ConversionError(f"{path}: not a MATPOWER case; baseMVA, bus, gen and branch are required")
    base = case.fields["baseMVA"]
    if not (isinstance(base, np.ndarray) and base.size == 1 and math.isfinite(base.item()) and base.item() > 0):
        raise ConversionError("mpc.baseMVA must be a positive number")
    base = base.item()
    bus, gen, branch = (_matrix(case, *shape) for shape in (
        ("bus", BUS_COLS), ("gen", GEN_COLS), ("branch", BRANCH_COLS)))
    dcline = _matrix(case, "dcline", DCLINE_COLS) if "dcline" in case.fields else np.zeros((0, DCLINE_COLS))
    _check(bus, gen, branch, dcline)
    equipment = [name for name in sorted(_EQUIPMENT & set(case.fields)) if np.size(case.fields[name])]
    if equipment:
        raise ConversionError(f"{path}: {listing(equipment)} equipment is not supported")
    ignored = sorted((set(case.fields) | case.ignored_fields) - _EQUIPMENT - _WITHOUT_EFFECT)
    if ignored:
        warn(f"Ignoring the case fields {listing(ignored)}.")
    if case.skipped_lines:
        warn(f"Skipped MATLAB statements that do not define case data (lines {listing(case.skipped_lines)}).")

    unusable = (gen[:, GEN_STATUS] > 0) & ~(np.isfinite(gen[:, VG]) & (gen[:, VG] > 0))
    if unusable.any():
        warn(f"Generators without a voltage setpoint (Vg) hold 1.0 pu ({unusable.sum()}).")
        gen[unusable, VG] = 1.0
    gen = np.vstack([dc_line_generators(bus, [
        (row[0], row[1], row[3], row[3] - row[15] - row[16] * row[3], row[7], row[8])
        for row in dcline if row[2] > 0]), gen])
    names = case.fields.get("bus_name")
    if not (isinstance(names, list) and len(names) == len(bus) and all(isinstance(name, str) for name in names)):
        names = None
    return from_matrices(base, frequency, bus, gen, branch, names, base_kv)


def dc_line_generators(bus, lines):
    """DC lines as pairs of generators, one drawing and one feeding in, that hold both ends at a voltage.

    ``lines`` hold (from bus, to bus, power in, power out, voltage from, voltage to). Put the
    result ahead of the other generators, whose setpoints then win. Marks the ends as PV buses.
    """
    rows = np.zeros((2 * len(lines), GEN_COLS))
    for k, (a, b, p_in, p_out, v_a, v_b) in enumerate(reversed(lines)):
        for row, end, p, v in ((rows[2 * k], a, -p_in, v_a), (rows[2 * k + 1], b, p_out, v_b)):
            row[[GEN_BUS, PG, VG, GEN_STATUS]] = end, p, v if v > 0 else 1.0, 1
            bus[(bus[:, BUS_I] == end) & (bus[:, BUS_TYPE] == PQ), BUS_TYPE] = PV
    if lines:
        warn("DC lines are modelled as a load and a generator with the scheduled power, and both ends hold their "
             f"voltage ({len(lines)}).")
    return rows


# --------------------------------------------------------------------------
# Balanced case -> three-phase tables


def from_matrices(base, f_hz, bus, gen, branch, names=None, base_kv=None):
    """Three-phase tables of a balanced case given as MATPOWER matrices.

    A generator whose setpoint VG is NaN never holds a voltage. Branches without impedance
    between buses of one voltage become ideal switches.
    """
    names = [f"{number:g}" for number in bus[:, BUS_I]] if names is None else names
    bus = bus.copy()
    missing = bus[:, BASE_KV] <= 0
    if missing.any():
        if not base_kv:
            raise ConversionError(f"The base voltage is zero at buses {listing(f'{n:g}' for n in bus[missing, BUS_I])}; "
                                  "give one with base_kv (--base-kv)")
        bus[missing, BASE_KV] = base_kv
    position = {number: i for i, number in enumerate(bus[:, BUS_I])}
    on = bus[:, BUS_TYPE] != NONE
    gen_at = np.array([position[number] for number in gen[:, GEN_BUS]], int)
    ends = np.array([[position[number] for number in row] for row in branch[:, [F_BUS, T_BUS]]], int).reshape(-1, 2)
    keep = (gen[:, GEN_STATUS] > 0) & on[gen_at]
    gen, gen_at = gen[keep], gen_at[keep]
    keep = (branch[:, BR_STATUS] > 0) & on[ends].all(axis=1)
    branch, ends = branch[keep], ends[keep]

    grid = _solve(base, bus, gen, gen_at, branch, ends, on, names)

    build = Builder(f_hz)
    for name, row, active in zip(names, bus, on):
        build.bus(name, row[BASE_KV], in_service=active)
    build.source("grid", grid.slack, grid.voltage * np.exp(1j * _ABC))
    for i in np.flatnonzero(on):
        if bus[i, PD] or bus[i, QD]:
            build.load(f"load_{names[i]}", i, (1, 2, 3), 0, bus[i, PD] / 3, bus[i, QD] / 3)
        if bus[i, GS] or bus[i, BS]:
            build.shunt(f"shunt_{names[i]}", i, (1, 2, 3), bus[i, GS] / 3, bus[i, BS] / 3)
    for i, power in grid.generation.items():
        if power.real < 0:                                   # it draws power: a load
            build.load(f"gen_{names[i]}", i, (1, 2, 3), 0, -power.real / 3, -power.imag / 3)
        elif power:
            build.sgen(f"gen_{names[i]}", i, (1, 2, 3), 0, power.real / 3, power.imag / 3)
    graph = sparse.coo_matrix((np.ones(len(ends)), ends.T), shape=(len(bus), len(bus)))
    distance = np.full(len(bus), len(bus))                   # rank of each bus on the way out from the source
    reached = breadth_first_order(graph, grid.slack, directed=False, return_predecessors=False)
    distance[reached] = np.arange(len(reached))
    for number, (row, (a, b)) in enumerate(zip(branch, ends.tolist()), 1):
        _add_branch(build, base, row, a, b, f"branch_{number}_{names[a]}_{names[b]}", distance[a] <= distance[b])

    if len(branch):
        warn("This format describes a balanced network: loads are split equally over the phases and zero-sequence "
             "impedances are set to the positive-sequence values.")
    if grid.held:
        warn(f"Voltage-controlled generation at {grid.held} buses is fixed at its power in the balanced power flow, "
             "because 3PHUPFFM has no voltage-controlled generators.")
    net = build.finish()
    net["case_vm_pu"] = pd.Series(grid.vm_pu)                # for the comparison in check()
    return net


def _is_ideal(bus, branch, ends):
    """Branches that join two buses of one voltage without any impedance."""
    kv = bus[:, BASE_KV][ends]
    return ((branch[:, BR_R] == 0) & (branch[:, BR_X] == 0) & np.isclose(kv[:, 0], kv[:, 1], rtol=1e-6)
            & np.isin(branch[:, TAP], (0, 1)) & (branch[:, SHIFT] == 0))


def _add_branch(build, base, row, a, b, name, fed_from_a):
    kv_a, kv_b = build.bus_kv[a], build.bus_kv[b]
    r, x, charging, ratio, shift = row[BR_R], row[BR_X], row[BR_B], row[TAP] or 1.0, row[SHIFT]
    zbase = kv_b**2 / base
    rating = row[RATE_A] if math.isfinite(row[RATE_A]) and row[RATE_A] > 0 else None

    def line(start, r, x, charging=0.0):
        line_type = build.sequence_type(name, r * zbase, x * zbase, charging / zbase / (2e-9 * np.pi * build.f_hz),
                                        rating and rating / (math.sqrt(3) * kv_b))
        build.line(name, start, b, (1, 2, 3), "sequence", line_type, 1.0)

    def charge(at_a, at_b):
        if charging:
            build.shunt(f"{name}:from", a, (1, 2, 3), 0, at_a * base / 3)
            build.shunt(f"{name}:to", b, (1, 2, 3), 0, at_b * base / 3)

    if math.isclose(kv_a, kv_b, rel_tol=1e-6) and ratio == 1 and shift == 0:
        if r == x == 0:
            build.switch(name, a, b, (1, 2, 3))
            charge(charging / 2, charging / 2)
        else:
            line(a, r, x, charging)
        return
    charge(charging / 2 / ratio**2, charging / 2)
    # The higher voltage is the hv side; MATPOWER's tap and phase shift sit at the from bus.
    from_is_hv = kv_a >= kv_b
    lag = (shift if from_is_hv else -shift) % 360
    odd = math.isclose(lag % 60, 30, abs_tol=1e-6)
    if not odd and not math.isclose((lag + 30) % 60, 30, abs_tol=1e-6):
        raise ConversionError(f"{name}: a phase shift of {shift:g} degrees is not a multiple of 30")
    rated, far = rating or base, b
    if r < 0 or x < 0:
        # Star equivalents of three-winding transformers can have such windings. Only a line can
        # carry a negative impedance, so one follows a nearly ideal transformer.
        ideal = IDEAL_VK_PERCENT / 100 * base / rated
        far = build.bus(f"{name}:middle", kv_b)
        line(far, r, x - ideal)
        r, x = 0.0, ideal
    # An odd multiple of 30 degrees needs one delta winding. At the end nearer the source it
    # leaves the other end, which may have no other one, with a ground reference.
    connections = ("yn", "yn") if not odd else ("d", "yn") if from_is_hv == fed_from_a else ("yn", "d")
    build.transformer(name, *((a, far) if from_is_hv else (far, a)), *connections, lag, rated, max(kv_a, kv_b),
                      min(kv_a, kv_b), 100 * math.hypot(r, x) * rated / base, 100 * r * rated / base,
                      tap_side="hv" if from_is_hv else "lv", tap_step_percent=abs(ratio - 1) * 100,
                      tap_pos=float(np.sign(ratio - 1)))


# --------------------------------------------------------------------------
# Balanced power flow


@dataclass
class _Solution:
    slack: int                      # row of the reference bus
    voltage: complex                # its voltage in pu
    generation: dict[int, complex]  # MW and Mvar of the other generators, by bus row
    held: int                       # buses whose reactive power comes from this power flow
    vm_pu: np.ndarray               # voltage magnitude at every bus row


def _solve(base, bus, gen, gen_at, branch, ends, on, names):
    """Newton power flow of the case without reactive limits, which is MATPOWER's default."""
    # Buses joined by ideal branches are one node.
    ideal = _is_ideal(bus, branch, ends)
    joins = sparse.coo_matrix((np.ones(ideal.sum()), ends[ideal].T), shape=(len(bus), len(bus)))
    count, node = connected_components(joins, directed=False)
    first = np.unique(node, return_index=True)[1]
    demand, shunt = np.zeros(count, complex), np.zeros(count, complex)
    np.add.at(demand, node, np.where(on, bus[:, PD] + 1j * bus[:, QD], 0))
    np.add.at(shunt, node, np.where(on, bus[:, GS] + 1j * bus[:, BS], 0) / base)
    np.add.at(shunt, node[ends[ideal, 0]], 1j * branch[ideal, BR_B])
    y = _admittance(count, shunt, branch[~ideal], node[ends[~ideal]])

    # The reference bus and the generators that hold a voltage elsewhere.
    regulates, kind = np.isfinite(gen[:, VG]), bus[gen_at, BUS_TYPE]
    references = list(dict.fromkeys(gen_at[regulates & (kind == REF)].tolist()))
    if not references and (regulates & (kind == PV)).any():
        references = [int(gen_at[regulates & (kind == PV)].min())]
        warn(f"No reference bus has a generator in service, so bus {names[references[0]]} is the reference, as "
             "MATPOWER chooses it.")
    if len(set(node[references])) != 1:
        raise ConversionError("3PHUPFFM needs exactly one reference bus with a generator in service; found "
                              f"{listing(names[i] for i in references) or 'none'}")
    slack = node[references[0]]
    regulates &= np.isin(kind, (PV, REF))
    setpoint = np.full(count, np.nan)
    setpoint[node[gen_at[regulates]]] = gen[regulates, VG]          # the last generator wins, as in MATPOWER
    differing = np.unique(node[gen_at[regulates]][gen[regulates, VG] != setpoint[node[gen_at[regulates]]]])
    if len(differing):
        warn(f"Generators at {listing(names[first[k]] for k in differing)} have different voltage setpoints; the last "
             "one is used.")
    holds = regulates & (node[gen_at] != slack)
    held = np.unique(node[gen_at[holds]])

    power = -demand
    np.add.at(power, node[gen_at], gen[:, PG] + 1j * gen[:, QG])
    uncharged = branch[~ideal]
    uncharged[:, BR_B] = 0
    series = _admittance(count, np.zeros(count), uncharged, node[ends[~ideal]])
    angle = np.radians(bus[first, VA])
    angle[slack] = np.radians(bus[references[0], VA])
    voltage = _voltages(y, power / base, slack, held, setpoint, bus[first, VM], angle, series)

    # Reactive power that the voltage-holding generators of each node must supply.
    reactive = (voltage * np.conj(y @ voltage) * base + demand).imag
    np.subtract.at(reactive, node[gen_at[~holds]], gen[~holds, QG])
    holding = np.unique(gen_at[holds])
    generation = {}
    for i in dict.fromkeys(gen_at.tolist()):
        if i != references[0]:
            here = gen_at == i
            q = gen[here & ~holds, QG].sum()
            if i in holding:
                q += reactive[node[i]] / (node[holding] == node[i]).sum()
            generation[i] = complex(gen[here, PG].sum(), q)
    return _Solution(references[0], voltage[slack], generation, len(holding), abs(voltage[node]))


def _admittance(n, shunt, branch, ends):
    z = branch[:, BR_R] + 1j * branch[:, BR_X]
    series = 1 / np.where(z == 0, 1e-8j, z)
    tap = np.where(branch[:, TAP] == 0, 1, branch[:, TAP]) * np.exp(1j * np.radians(branch[:, SHIFT]))
    to_to = series + 0.5j * branch[:, BR_B]
    a, b = ends.T
    values = np.concatenate([to_to / abs(tap) ** 2, -series / tap.conj(), -series / tap, to_to])
    return sparse.csr_matrix((values, (np.r_[a, a, b, b], np.r_[a, b, a, b])), shape=(n, n)) + sparse.diags(shunt)


def _voltages(y, power, slack, held, setpoint, size, angle, series):
    """Node voltages from the stored state or, if that fails, from a flat start.

    The flat start has the angles that phase-shifting transformers impose on an unloaded
    network without charging, whose admittance matrix is ``series``.
    """
    live = (label := connected_components(abs(y), directed=False)[1]) == label[slack]
    pq_or_pv = np.setdiff1d(np.flatnonzero(live), [slack])
    pq = np.setdiff1d(pq_or_pv, held)
    flat = np.full(len(size), np.exp(1j * angle[slack]))
    if len(pq_or_pv):
        flat[pq_or_pv] = spsolve(series[pq_or_pv][:, pq_or_pv].tocsc(),
                                 -series[pq_or_pv][:, [slack]].toarray().ravel() * flat[slack])
    fixed = np.isin(np.arange(len(size)), [slack, *held])
    for start, turn in ((np.where(size > 0, size, 1), angle), (np.ones(len(size)), np.angle(flat))):
        voltage = _newton(y, power, np.where(fixed, setpoint, start) * np.exp(1j * turn), pq_or_pv, pq)
        if voltage is not None and PLAUSIBLE_PU[0] < abs(voltage[live]).min() \
                and abs(voltage[live]).max() < PLAUSIBLE_PU[1]:
            return voltage
    raise ConversionError("The balanced power flow of the case did not converge to plausible voltages")


def _newton(y, power, voltage, pq_or_pv, pq):
    for _ in range(30):
        current = y @ voltage
        mismatch = voltage * current.conj() - power
        residual = np.r_[mismatch.real[pq_or_pv], mismatch.imag[pq]]
        if not np.isfinite(residual).all():
            return None
        if len(residual) == 0 or np.abs(residual).max() < 1e-8:
            return voltage
        v, unit = sparse.diags(voltage), sparse.diags(voltage / abs(voltage))
        by_angle = (1j * v @ (sparse.diags(current) - y @ v).conj()).tocsr()
        by_size = (v @ (y @ unit).conj() + sparse.diags(current.conj()) @ unit).tocsr()
        jacobian = sparse.bmat([[by_angle[pq_or_pv][:, pq_or_pv].real, by_size[pq_or_pv][:, pq].real],
                                [by_angle[pq][:, pq_or_pv].imag, by_size[pq][:, pq].imag]], format="csc")
        step = np.atleast_1d(spsolve(jacobian, -residual))
        angle, size = np.angle(voltage), abs(voltage)
        angle[pq_or_pv] += step[:len(pq_or_pv)]
        size[pq] += step[len(pq_or_pv):]
        voltage = size * np.exp(1j * angle)
    return None


# --------------------------------------------------------------------------
# Reading the file


@dataclass
class _Case:
    fields: dict[str, Any] = field(default_factory=dict)
    ignored_fields: set[str] = field(default_factory=set)
    skipped_lines: list[int] = field(default_factory=list)


def read_case(text: str) -> _Case:
    """Interpret MATPOWER source into its ``mpc`` fields (numpy matrices, strings, lists for
    cell arrays, dicts for nested structs)."""
    return _Reader(_statements(text)).run()


def _read_mat(path):
    try:
        case = loadmat(path, struct_as_record=False)["mpc"][0, 0]
        fields = {name: getattr(case, name) for name in case._fieldnames}
    except NotImplementedError as exc:                       # version 7.3 files are HDF5
        raise ConversionError(f"{path}: save the case with MATLAB's -v7 option; version 7.3 files cannot be "
                              "read") from exc
    except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
        raise ConversionError(f"{path}: not a readable MATPOWER case; it must hold a struct named mpc") from exc
    if "bus_name" in fields:
        fields["bus_name"] = [str(np.ravel(name)[0]) if np.size(name) else "" for name in np.ravel(fields["bus_name"])]
    return _Case(fields)


def _text(path):
    raw = path.read_bytes().removeprefix(b"\xef\xbb\xbf")
    if b"\x00" in raw:
        raise ConversionError(f"{path}: not a MATPOWER case file (it contains binary data)")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("latin-1")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _matrix(case, name, columns):
    """The first ``columns`` columns of ``mpc.<name>`` as a new array."""
    value = case.fields[name]
    if not isinstance(value, np.ndarray) or value.dtype.kind not in "biuf" or value.ndim != 2:
        raise ConversionError(f"mpc.{name} is not a numeric matrix")
    if value.size and value.shape[1] < columns:
        raise ConversionError(f"mpc.{name} has {value.shape[1]} columns; at least {columns} are needed")
    return np.array(value[:, :columns], float) if value.size else np.zeros((0, columns))


def _check(bus, gen, branch, dcline):
    numbers = bus[:, BUS_I]
    if len(set(numbers)) != len(numbers):
        raise ConversionError("mpc.bus: bus numbers are not unique")
    for name, table, needed, ends in (
            ("bus", bus, (BUS_I, BUS_TYPE, PD, QD, GS, BS, VM, VA, BASE_KV), ()),
            ("gen", gen, (GEN_BUS, PG, QG, GEN_STATUS), (GEN_BUS,)),
            ("branch", branch, (F_BUS, T_BUS, BR_R, BR_X, BR_B, TAP, SHIFT, BR_STATUS), (F_BUS, T_BUS)),
            ("dcline", dcline, (0, 1, 2, 3, 7, 8, 15, 16), (0, 1))):
        for problem, rows in (
                ("missing or infinite values", ~np.isfinite(table[:, needed]).all(axis=1)),
                ("buses that are not in mpc.bus", ~np.isin(table[:, ends], numbers).all(axis=1)),
                ("unknown bus types", ~np.isin(table[:, BUS_TYPE], (PQ, PV, REF, NONE)) if name == "bus" else []),
                ("negative ratios", table[:, TAP] < 0 if name == "branch" else []),
                ("the same bus at both ends", table[:, ends[0]] == table[:, ends[1]] if len(ends) == 2 else [])):
            if np.any(rows):
                raise ConversionError(f"mpc.{name}: {problem} in rows {listing(np.flatnonzero(rows) + 1)}")


# --------------------------------------------------------------------------
# MATLAB interpreter

_SAVECASE = "Save the evaluated case from MATPOWER with savecase and convert that file."

# Values (1-based) returned by MATPOWER's index functions, in output order, and the names that
# define_constants gives them.
_IDX_FUNCS = {
    "idx_bus": (1, 2, 3, 4, *range(1, 18)),
    "idx_brch": (*range(1, 12), 14, 15, 16, 17, 18, 19, 12, 13, 20, 21),
    "idx_gen": (*range(1, 11), 22, 23, 24, 25, *range(11, 22)),
    "idx_cost": (1, 2, 1, 2, 3, 4, 5),
    "idx_area": (1, 2),
}
_IDX_NAMES = {
    "idx_bus": "PQ PV REF NONE BUS_I BUS_TYPE PD QD GS BS BUS_AREA VM VA BASE_KV ZONE VMAX VMIN",
    "idx_brch": "F_BUS T_BUS BR_R BR_X BR_B RATE_A RATE_B RATE_C TAP SHIFT BR_STATUS",
    "idx_gen": "GEN_BUS PG QG QMAX QMIN VG MBASE GEN_STATUS PMAX PMIN",
}
_V1_OUTPUTS = ("baseMVA", "bus", "gen", "branch", "areas", "gencost")
_CORE = {"bus", "gen", "branch", "baseMVA", "gencost", "dcline"}
_BLOCKS = {"if", "for", "parfor", "while", "switch", "try", "spmd"}
_ENDS = {"end", "endif", "endfor", "endwhile", "endswitch", "end_try_catch", "endfunction"}


class _Unsupported(Exception):
    """MATLAB outside the interpreted data subset."""


_ALL = object()  # a bare ':' subscript
_UNKNOWN = object()  # a local variable whose value could not be computed


# --------------------------------------------------------------------------
# Source text -> statements


_SPECIAL = re.compile(r"['\"%\[\]{}()]|\.\.\.")
_TRANSPOSE_AFTER = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_)]}.'")


def _string_end(text: str, start: int) -> int:
    """Index just past the string literal opening at ``start`` (quotes are
    escaped by doubling), or -1 when it is not closed."""
    quote, i = text[start], start + 1
    while True:
        k = text.find(quote, i)
        if k < 0 or text.find("\n", i, k) >= 0:
            return -1
        if not text.startswith(quote, k + 1):
            return k + 1
        i = k + 2


def _statements(text: str) -> list[tuple[int, str]]:
    """Split MATLAB source into ``(line, statement)`` pairs with comments and
    ``...`` continuations removed. Inside brackets newlines are kept (they
    separate matrix rows); elsewhere ``;``, ``,`` and newlines end statements."""
    out: list[tuple[int, str]] = []
    buf: list[str] = []
    start = depth = opened_at = block_comment = 0

    def flush():
        stmt = "".join(buf).strip()
        if stmt:
            out.append((start, stmt))
        buf.clear()

    for lineno, line in enumerate(text.split("\n"), 1):
        bare = line.strip()
        if bare == "%{":
            block_comment += 1
            continue
        if block_comment:
            block_comment -= bare == "%}"
            continue
        if not buf:
            start = lineno
        if depth and not _SPECIAL.search(line):  # a plain matrix row
            buf += (line, "\n")
            continue
        i, n, seg, cont = 0, len(line), 0, False
        while i < n:
            c = line[i]
            if c == "%":
                break
            if c == "." and line.startswith("...", i):
                cont = True
                break
            if c == "'" or c == '"':
                if c == "'" and i and line[i - 1] in _TRANSPOSE_AFTER:
                    i += 1
                    continue
                i = _string_end(line, i)
                if i < 0:
                    raise ConversionError(f"MATPOWER case line {lineno}: unterminated string.")
                continue
            if c in "[{(":
                if not depth:
                    opened_at = lineno
                depth += 1
            elif c in "]})":
                depth -= 1
                if depth < 0:
                    raise ConversionError(f"MATPOWER case line {lineno}: unbalanced '{c}'.")
            elif not depth and (c == ";" or c == ","):
                buf.append(line[seg:i])
                flush()
                start, seg = lineno, i + 1
            i += 1
        buf.append(line[seg:i])
        if cont:
            buf.append(" ")
        elif depth:
            buf.append("\n")
        else:
            flush()
    if depth:
        raise ConversionError(f"MATPOWER case line {opened_at}: bracket is never closed.")
    flush()
    return out


# --------------------------------------------------------------------------
# Literals


_ROW_SPLIT = re.compile(r"[;\n]")
_CELL_TOKEN = re.compile(r"""'(?:[^'\n]|'')*'|"(?:[^"\n]|"")*"|[;\n]|[ \t,]+|[^\s,;'"]+""")


def _numeric_matrix(body: str, name: str) -> np.ndarray | None:
    """A ``[...]`` body of plain numbers as a 2-D array, or None when it holds
    anything else (left to the expression evaluator)."""
    rows: list[list[float]] = []
    for row in _ROW_SPLIT.split(body.replace(",", " ")):
        tokens = row.split()
        if not tokens:
            continue
        try:
            values = [float(t) for t in tokens]
        except ValueError:
            return None
        if rows and len(values) != len(rows[0]):
            raise ConversionError(f"{name} row {len(rows) + 1} has {len(values)} values; expected {len(rows[0])}.")
        rows.append(values)
    return np.array(rows, dtype=float) if rows else np.zeros((0, 0))


def _unquote(token: str) -> str:
    return token[1:-1].replace(token[0] * 2, token[0])


def _cell(body: str) -> list:
    """A ``{...}`` body of strings and numbers. A single row or column becomes
    a flat list."""
    rows: list[list] = [[]]
    pos = 0
    while pos < len(body):
        m = _CELL_TOKEN.match(body, pos)
        if not m:
            raise _Unsupported("cell array")
        tok, pos = m.group(), m.end()
        if tok in (";", "\n"):
            if rows[-1]:
                rows.append([])
        elif tok[0] in "'\"":
            rows[-1].append(_unquote(tok))
        elif tok.strip(" \t,"):
            try:
                rows[-1].append(float(tok))
            except ValueError:
                raise _Unsupported("cell array") from None
    rows = [r for r in rows if r]
    if len(rows) == 1:
        return rows[0]
    if all(len(r) == 1 for r in rows):
        return [r[0] for r in rows]
    return rows


# --------------------------------------------------------------------------
# Expressions


_EXPR_TOKEN = re.compile(r"""
    (?P<ws>[ \t]+)
  | (?P<nl>\n)
  | (?P<num>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)
  | (?P<id>[A-Za-z_]\w*)
  | (?P<op>\.\*|\./|\.\^|\.'|==|~=|!=|<=|>=|&&|\|\||[-+*/^()\[\]{},;:.'~!<>&|=@\\])
""", re.X)


@dataclass
class _Tok:
    kind: str
    value: str
    spaced: bool  # whitespace before it: separates elements inside brackets


def _tokenize(text: str) -> list[_Tok]:
    toks: list[_Tok] = []
    pos, spaced = 0, False
    while pos < len(text):
        c = text[pos]
        if c == "'" or c == '"':
            prev = toks[-1] if toks else None
            if not (c == "'" and prev and not spaced
                    and (prev.kind in ("num", "id") or prev.value in (")", "]", "}", "'", ".'"))):
                end = _string_end(text, pos)
                if end < 0:
                    raise _Unsupported("string")
                toks.append(_Tok("str", _unquote(text[pos:end]), spaced))
                pos, spaced = end, False
                continue
        m = _EXPR_TOKEN.match(text, pos)
        if not m:
            raise _Unsupported(f"character {c!r}")
        if m.lastgroup == "ws":
            spaced = True
        else:
            toks.append(_Tok(m.lastgroup, m.group(), spaced))
            spaced = False
        pos = m.end()
    return toks


def _num(value: Any) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value
    raise _Unsupported("non-numeric value")


def _scalar(value: Any) -> float:
    arr = _num(value)
    if arr.size != 1:
        raise _Unsupported("expected a scalar")
    return float(arr.reshape(-1)[0])


def _truth(value: Any) -> bool:
    arr = _num(value)
    return bool(arr.size) and bool(np.all(arr != 0))


def _scalar_array(x: float) -> np.ndarray:
    return np.array([[x]], dtype=float)


def _elementwise(fn, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if a.shape != b.shape and a.size != 1 and b.size != 1:
        raise _Unsupported("matrix dimensions do not agree")
    with np.errstate(all="ignore"):
        return np.asarray(fn(a, b), dtype=float)


def _positions(sub: Any, length: int) -> np.ndarray:
    if sub is _ALL:
        return np.arange(length)
    flat = _num(sub).reshape(-1)
    if flat.size and (np.any(flat != np.round(flat)) or flat.min() < 1 or flat.max() > length):
        raise _Unsupported("index out of range")
    return flat.astype(np.int64) - 1


def _index(arr: np.ndarray, subs: list) -> np.ndarray:
    if len(subs) == 2:
        rows, cols = _positions(subs[0], arr.shape[0]), _positions(subs[1], arr.shape[1])
        return arr[np.ix_(rows, cols)]
    if len(subs) == 1 and (arr.shape[0] == 1 or arr.shape[1] == 1):
        picked = arr.reshape(-1)[_positions(subs[0], arr.size)]
        return picked.reshape(1, -1) if arr.shape[0] == 1 else picked.reshape(-1, 1)
    raise _Unsupported("subscript")


_BINARY = {
    "+": np.add, "-": np.subtract, ".*": np.multiply, "./": np.divide, ".^": np.power,
    "==": np.equal, "~=": np.not_equal, "!=": np.not_equal, "<": np.less, ">": np.greater,
    "<=": np.less_equal, ">=": np.greater_equal,
    "&": lambda a, b: (a != 0) & (b != 0), "|": lambda a, b: (a != 0) | (b != 0),
}
_FUNCS = {
    "sin": np.sin, "cos": np.cos, "tan": np.tan, "asin": np.arcsin, "acos": np.arccos,
    "atan": np.arctan, "sqrt": np.sqrt, "abs": np.abs, "exp": np.exp, "log": np.log,
    "log10": np.log10, "round": np.round, "floor": np.floor, "ceil": np.ceil,
}
_CONSTS = {
    "pi": math.pi, "Inf": math.inf, "inf": math.inf, "NaN": math.nan, "nan": math.nan,
    "eps": float(np.finfo(float).eps), "true": 1.0, "false": 0.0,
}
# Binary operators from lowest to highest precedence, down to comparisons;
# ranges, + -, * / and ^ follow in their own methods, as in MATLAB.
_LEVELS = (("||",), ("&&",), ("|",), ("&",), ("==", "~=", "!=", "<", ">", "<=", ">="))


class _Expr:
    """Recursive-descent evaluator for MATLAB arithmetic on numeric matrices
    (every value is a 2-D float array; strings only as literals)."""

    def __init__(self, text: str, reader: _Reader):
        self.toks = _tokenize(text)
        self.i = 0
        self.reader = reader
        self.in_brackets = [False]

    def peek(self, offset: int = 0) -> _Tok | None:
        j = self.i + offset
        return self.toks[j] if j < len(self.toks) else None

    def at(self, *values: str) -> bool:
        tok = self.peek()
        return tok is not None and tok.kind == "op" and tok.value in values

    def take(self, value: str) -> None:
        if not self.at(value):
            raise _Unsupported(f"expected {value!r}")
        self.i += 1

    def nested(self, inner: bool, parse):
        self.in_brackets.append(inner)
        try:
            return parse()
        finally:
            self.in_brackets.pop()

    def evaluate(self) -> Any:
        value = self.expr()
        if self.peek() is not None:
            raise _Unsupported(f"unexpected {self.peek().value!r}")
        return value

    def expr(self) -> Any:
        return self.binary(0)

    def binary(self, level: int) -> Any:
        if level == len(_LEVELS):
            return self.range_()
        left = self.binary(level + 1)
        while self.at(*_LEVELS[level]):
            op = self.peek().value
            self.i += 1
            right = self.binary(level + 1)
            if op == "||":
                left = _scalar_array(float(_truth(left) or _truth(right)))
            elif op == "&&":
                left = _scalar_array(float(_truth(left) and _truth(right)))
            else:
                left = _elementwise(_BINARY[op], _num(left), _num(right))
        return left

    def range_(self) -> Any:
        first = self.additive()
        if not self.at(":") or self.ends_subscript(1):
            return first
        self.i += 1
        parts = [first, self.additive()]
        if self.at(":"):
            self.i += 1
            parts.append(self.additive())
        start, *rest = (_scalar(p) for p in parts)
        step, stop = rest if len(rest) == 2 else (1.0, rest[0])
        if not all(math.isfinite(v) for v in (start, step, stop)) or step == 0:
            raise _Unsupported("range")
        count = math.floor((stop - start) / step + 1e-10) + 1
        return (start + step * np.arange(max(count, 0))).reshape(1, -1)

    def ends_subscript(self, offset: int) -> bool:
        tok = self.peek(offset)
        return tok is None or (tok.kind == "op" and tok.value in (",", ")"))

    def additive(self) -> Any:
        left = self.multiplicative()
        while self.at("+", "-"):
            tok, nxt = self.peek(), self.peek(1)
            # Inside brackets "[1 -2]" is two elements; "[1 - 2]" is one.
            if self.in_brackets[-1] and tok.spaced and nxt is not None and not nxt.spaced:
                break
            self.i += 1
            right = self.multiplicative()
            left = _elementwise(_BINARY[tok.value], _num(left), _num(right))
        return left

    def multiplicative(self) -> Any:
        left = self.unary()
        while self.at("*", "/", ".*", "./"):
            op = self.peek().value
            self.i += 1
            a, b = _num(left), _num(self.unary())
            if op in (".*", "./") or a.size == 1 or b.size == 1:
                if op == "/" and b.size != 1:
                    raise _Unsupported("matrix division")
                left = _elementwise(np.multiply if "*" in op else np.divide, a, b)
            elif op == "*" and a.shape[1] == b.shape[0]:
                left = a @ b
            else:
                raise _Unsupported(f"matrix {op}")
        return left

    def unary(self) -> Any:
        if self.at("-", "+", "~", "!"):
            op = self.peek().value
            self.i += 1
            value = _num(self.nested(self.in_brackets[-1], self.unary))
            if op == "+":
                return value
            return -value if op == "-" else (value == 0).astype(float)
        return self.power()

    def power(self) -> Any:
        base = self.postfix()
        while self.at("^", ".^"):
            op = self.peek().value
            self.i += 1
            sign = 1.0
            if self.at("-", "+"):
                sign = -1.0 if self.peek().value == "-" else 1.0
                self.i += 1
            a, exponent = _num(base), _num(self.postfix()) * sign
            if op == "^" and (a.size != 1 or exponent.size != 1):
                raise _Unsupported("matrix power")
            base = _elementwise(np.power, a, exponent)
        return base

    def postfix(self) -> Any:
        value = self.primary()
        while self.at("'", ".'"):
            self.i += 1
            value = _num(value).T
        return value

    def primary(self) -> Any:
        tok = self.peek()
        if tok is None:
            raise _Unsupported("incomplete expression")
        self.i += 1
        if tok.kind == "num":
            return _scalar_array(float(tok.value))
        if tok.kind == "str":
            return tok.value
        if tok.kind == "id":
            return self.name(tok.value)
        if tok.value == "(":
            value = self.nested(False, self.expr)
            self.take(")")
            return value
        if tok.value == "[":
            return self.nested(True, self.matrix)
        raise _Unsupported(f"unexpected {tok.value!r}")

    def name(self, name: str) -> Any:
        reader = self.reader
        if name == reader.struct:
            path = []
            while self.at("."):
                self.i += 1
                tok = self.peek()
                if tok is None or tok.kind != "id":
                    raise _Unsupported("field name")
                path.append(tok.value)
                self.i += 1
            value = reader.get_field(path)
        elif name in reader.vars:
            value = reader.vars[name]
            if value is _UNKNOWN:
                raise _Unsupported(f"{name} is not known")
        elif name in reader.v1:
            value = reader.get_field([reader.v1[name]])
        elif name in _CONSTS:
            return _scalar_array(_CONSTS[name])
        elif name in _FUNCS and self.at("("):
            self.i += 1
            arg = _num(self.nested(False, self.expr))
            self.take(")")
            with np.errstate(all="ignore"):
                return np.asarray(_FUNCS[name](arg), dtype=float)
        else:
            raise _Unsupported(f"unknown name {name!r}")
        if self.at("("):
            self.i += 1
            return _index(_num(value), self.nested(False, self.subscripts))
        return value

    def subscripts(self) -> list:
        """The comma-separated subscripts of ``x(...)``; '(' already consumed."""
        subs: list = []
        while True:
            if self.at(":") and self.ends_subscript(1):
                self.i += 1
                subs.append(_ALL)
            else:
                subs.append(_num(self.expr()))
            if not self.at(","):
                self.take(")")
                return subs
            self.i += 1

    def matrix(self) -> np.ndarray:
        """A ``[...]`` literal; '[' already consumed."""
        rows: list[list[np.ndarray]] = [[]]
        while True:
            tok = self.peek()
            if tok is None:
                raise _Unsupported("unclosed '['")
            self.i += 1
            if tok.kind == "op" and tok.value == "]":
                break
            if tok.kind == "nl" or (tok.kind == "op" and tok.value == ";"):
                rows.append([])
            elif not (tok.kind == "op" and tok.value == ","):
                self.i -= 1
                rows[-1].append(_num(self.expr()))
        built = []
        for row in rows:
            parts = [p for p in row if p.size]
            if parts:
                if any(p.shape[0] != parts[0].shape[0] for p in parts):
                    raise _Unsupported("ragged concatenation")
                built.append(np.hstack(parts))
        if not built:
            return np.zeros((0, 0))
        if any(r.shape[1] != built[0].shape[1] for r in built):
            raise _Unsupported("ragged concatenation")
        return np.vstack(built)


def _assign(target: np.ndarray, subs_expr: _Expr, value: Any) -> np.ndarray:
    """``target(subs) = value`` without growing the matrix."""
    subs_expr.take("(")
    subs = subs_expr.subscripts()
    if subs_expr.peek() is not None or len(subs) != 2:
        raise _Unsupported("subscripted assignment")
    rows, cols = _positions(subs[0], target.shape[0]), _positions(subs[1], target.shape[1])
    value = _num(value)
    if value.size != 1 and value.shape != (len(rows), len(cols)):
        raise _Unsupported("assignment dimensions do not agree")
    out = target.copy()
    out[np.ix_(rows, cols)] = value
    return out


# --------------------------------------------------------------------------
# Statements


_HEADER = re.compile(r"function\b\s*(?:(\[[^\]]*\]|[A-Za-z_]\w*)\s*=\s*)?([A-Za-z_]\w*)")
_TARGET = re.compile(r"([A-Za-z_]\w*)((?:\s*\.\s*[A-Za-z_]\w*)*)\s*(\(.*\))?", re.S)
_MULTI = re.compile(r"\[([\w\s,]*)\]")
_NAMES = re.compile(r"[\s,]+")


def _split_assignment(stmt: str) -> tuple[str, str] | None:
    """``(lhs, rhs)`` of ``lhs = rhs``, or None if the statement is not an
    assignment. Scanning stops at the '='."""
    depth, i, n = 0, 0, len(stmt)
    while i < n:
        c = stmt[i]
        if c in "'\"" and not (c == "'" and i and stmt[i - 1] in _TRANSPOSE_AFTER):
            i = _string_end(stmt, i)
            if i < 0:
                return None
            continue
        if c in "[{(":
            depth += 1
        elif c in "]})":
            depth -= 1
        elif c == "=" and not depth:
            if stmt.startswith("=", i + 1) or (i and stmt[i - 1] in "<>~!="):
                return None
            return stmt[:i].strip(), stmt[i + 1:].strip()
        i += 1
    return None


def _keyword(stmt: str) -> str:
    m = re.match(r"[A-Za-z_]\w*", stmt)
    return m.group() if m else ""


class _Reader:
    """Interprets the statements of a case file into ``mpc`` fields."""

    def __init__(self, statements: list[tuple[int, str]]):
        self.stmts = statements
        self.case = _Case()
        self.vars: dict[str, Any] = {}
        self.struct = "mpc"
        self.v1: dict[str, str] = {}  # version 1 output variable -> field
        self.seen_function = False

    def get_field(self, path: list[str]) -> Any:
        node: Any = self.case.fields
        for key in path:
            if not isinstance(node, dict) or key not in node:
                raise _Unsupported(f"{'.'.join(path)} is not defined")
            node = node[key]
        return node

    def set_field(self, path: list[str], value: Any) -> None:
        node = self.case.fields
        for key in path[:-1]:
            if not isinstance(node.get(key), dict):
                node[key] = {}
            node = node[key]
        node[path[-1]] = value

    def forget_field(self, name: str) -> None:
        self.case.fields.pop(name, None)
        self.case.ignored_fields.add(name)

    def run(self) -> _Case:
        self.block(0, len(self.stmts))
        return self.case

    def block(self, lo: int, hi: int) -> bool:
        """Interpret statements ``lo:hi``; False once ``return`` or a
        subfunction ends the case."""
        i = lo
        while i < hi:
            line, stmt = self.stmts[i]
            kw = _keyword(stmt)
            if kw == "function":
                if self.seen_function:
                    return False
                self.seen_function = True
                self.header(stmt)
            elif kw == "return":
                return False
            elif kw in _BLOCKS:
                end = self.block_end(i)
                if kw != "if":
                    self.skip_block(i, end)
                elif not self.run_if(i, end):
                    return False
                i = end
            elif kw not in _ENDS:  # a bare 'end' closes the main function
                self.statement(line, stmt)
            i += 1
        return True

    def header(self, stmt: str) -> None:
        m = _HEADER.match(stmt)
        if not m:
            return
        outputs = m.group(1)
        if outputs and outputs.startswith("["):
            names = [n for n in _NAMES.split(outputs[1:-1]) if n]
            if len(names) == 1:
                self.struct = names[0]
            else:
                self.v1 = dict(zip(names, _V1_OUTPUTS))
        elif outputs:
            self.struct = outputs

    def block_end(self, i: int) -> int:
        depth = 0
        for j in range(i, len(self.stmts)):
            kw = _keyword(self.stmts[j][1])
            if kw in _BLOCKS:
                depth += 1
            elif kw in _ENDS:
                depth -= 1
                if not depth:
                    return j
        raise ConversionError(f"MATPOWER case line {self.stmts[i][0]}: block is never closed by 'end'.")

    def run_if(self, i: int, end: int) -> bool:
        """Run the branch of an if/elseif/else block whose condition holds."""
        branches: list[tuple[str | None, int]] = [(self.stmts[i][1][2:], i)]
        depth = 0
        for j in range(i + 1, end):
            kw = _keyword(self.stmts[j][1])
            if kw in _BLOCKS:
                depth += 1
            elif kw in _ENDS:
                depth -= 1
            elif not depth and kw == "elseif":
                branches.append((self.stmts[j][1][6:], j))
            elif not depth and kw == "else":
                branches.append((None, j))
        bounds = [b for _, b in branches] + [end]
        for k, (cond, start) in enumerate(branches):
            if cond is not None:
                try:
                    if not _truth(_Expr(cond, self).evaluate()):
                        continue
                except _Unsupported:
                    self.skip_block(i, end)
                    return True
            return self.block(start + 1, bounds[k + 1])
        return True

    def skip_block(self, i: int, end: int) -> None:
        """Skip code the interpreter cannot follow, unless it changes case data."""
        for line, stmt in self.stmts[i:end + 1]:
            kind, names = self.target(stmt)
            if kind == "field" and names in _CORE | {"mpc"}:
                raise ConversionError(
                    f"MATPOWER case line {line}: the MATLAB code here changes mpc.{names} in a way that cannot be "
                    f"interpreted here. {_SAVECASE}"
                )
            if kind == "field":
                self.forget_field(names)
                continue
            for var in names:
                self.vars[var] = _UNKNOWN
            if _keyword(stmt) not in _BLOCKS | _ENDS | {"else", "elseif"}:
                self.case.skipped_lines.append(line)

    def target(self, stmt: str) -> tuple[str, Any]:
        """``("field", name)`` for a statement assigning an mpc field, else
        ``("vars", names)`` with the local variables it assigns (maybe none)."""
        split = _split_assignment(stmt)
        if split is None:
            return "vars", []
        multi = _MULTI.fullmatch(split[0])
        if multi:
            return "vars", [n for n in _NAMES.split(multi.group(1)) if n]
        m = _TARGET.fullmatch(split[0])
        if not m:
            return "vars", []
        root, path = m.group(1), m.group(2).replace(" ", "").split(".")[1:]
        if root == self.struct:
            return "field", path[0] if path else "mpc"
        if root in self.v1:
            return "field", self.v1[root]
        return "vars", [root]

    def statement(self, line: int, stmt: str) -> None:
        split = _split_assignment(stmt)
        m = _TARGET.fullmatch(split[0]) if split else None
        if split and _MULTI.fullmatch(split[0]):
            names = [n for n in _NAMES.split(_MULTI.fullmatch(split[0]).group(1)) if n]
            values = _IDX_FUNCS.get(split[1].removesuffix("()").strip())
            for k, name in enumerate(names):
                self.vars[name] = _scalar_array(values[k]) if values and k < len(values) else _UNKNOWN
            if values is None:
                self.case.skipped_lines.append(line)
            return
        if stmt == "define_constants":
            for function, names in _IDX_NAMES.items():
                self.vars.update(zip(names.split(), map(_scalar_array, _IDX_FUNCS[function])))
            return
        if not m:
            self.case.skipped_lines.append(line)
            return
        lhs_root, subs_text = m.group(1), m.group(3)
        path = m.group(2).replace(" ", "").split(".")[1:]
        if lhs_root == self.struct and not path:
            raise ConversionError(f"MATPOWER case line {line}: mpc is built by code that cannot be interpreted here. "
                             f"{_SAVECASE}")
        if lhs_root == self.struct:
            field_path = path
        elif lhs_root in self.v1 and not path:
            field_path = [self.v1[lhs_root]]
        else:
            field_path = None
        top = field_path[0] if field_path else None
        try:
            value = self.value(split[1], top, line)
            if subs_text is not None:
                current = self.get_field(field_path) if field_path else self.vars.get(lhs_root)
                if current is None or current is _UNKNOWN:
                    raise _Unsupported("indexed assignment to an unknown value")
                value = _assign(_num(current), _Expr(subs_text, self), value)
        except _Unsupported:
            if top in _CORE:
                raise ConversionError(
                    f"MATPOWER case line {line}: cannot interpret the MATLAB code that sets mpc.{top}. {_SAVECASE}"
                ) from None
            if top:
                self.forget_field(top)
            else:
                self.vars[lhs_root] = _UNKNOWN
                self.case.skipped_lines.append(line)
            return
        if field_path:
            self.set_field(field_path, value)
        else:
            self.vars[lhs_root] = value

    def value(self, rhs: str, top: str | None, line: int) -> Any:
        if rhs.startswith("[") and rhs.endswith("]"):
            try:
                parsed = _numeric_matrix(rhs[1:-1], f"mpc.{top}" if top else "Matrix")
            except ConversionError as exc:
                raise ConversionError(f"MATPOWER case line {line}: {exc}") from None
            if parsed is not None:
                return parsed
        if rhs.startswith("{") and rhs.endswith("}"):
            return _cell(rhs[1:-1])
        return _Expr(rhs, self).evaluate()
