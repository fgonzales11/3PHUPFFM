"""The builder that all readers share, format selection, the check and the command line."""

import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from networks.converter import ConversionError, ConversionWarning, check, convert, load_smartds
from networks.converter import __main__ as cli
from networks.converter.builder import Builder, Conductor, kron_reduce, overhead_matrices

REPOSITORY = Path(__file__).resolve().parents[3]
FEEDER = Path(__file__).parent / "fixtures" / "matpower" / "powercad_feeder.m"
FT, MILE = 0.3048, 1.609344
BALANCED = np.exp(-2j * np.pi / 3 * np.arange(3))


def feeder(voltage=1.02 * BALANCED, **load):
    build = Builder(f_hz=60)
    source, end = build.bus("source", 4.16), build.bus("end", 4.16)
    build.source("grid", source, voltage, 1e-4j, 1e-4j)
    line_type = build.matrix_type("line", np.eye(3) * (0.2 + 0.4j) + 0.1j)
    build.line("line", source, end, (1, 2, 3), "matrix", line_type, 1.0)
    build.load("load", end, (1, 2, 3), 0, [0.1, 0.2, 0.3], 0.05, **load)
    return build, end


def save(net, path):
    with path.open("wb") as stream:
        pickle.dump(net, stream)
    return path


# ---- unbalance ----------------------------------------------------------------------


def test_every_phase_keeps_its_own_load_line_and_voltage(phasors):
    build, end = feeder()
    lateral = build.bus("lateral", 4.16, phases=(2,))
    build.line("tap", end, lateral, (2,), "matrix", build.matrix_type("single", 0.5 + 0.5j), 0.5)
    build.load("house", lateral, (2,), 0, 0.05, 0.02)
    build.load("motor", end, (3,), 1, 0.04, 0.01)
    net = build.finish()
    v = phasors(net)

    # The same feeder by hand, in kV and MW.
    z, z1 = np.eye(3) * (0.2 + 0.4j) + 0.1j, (0.5 + 0.5j) * 0.5
    source = 1.02 * 4.16 / np.sqrt(3) * BALANCED
    at, tap = source.copy(), source[1]
    for _ in range(200):
        house = np.conj((0.05 + 0.02j) / tap)
        motor = np.conj((0.04 + 0.01j) / (at[2] - at[0]))
        current = np.conj((np.array([0.1, 0.2, 0.3]) + 0.05j) / at) + [-motor, house, motor]
        at = source - z @ current
        tap = at[1] - z1 * house
    base = 4.16 / np.sqrt(3)
    np.testing.assert_allclose(v["end"], at / base, atol=1e-5)
    np.testing.assert_allclose(v["lateral"], [tap / base], atol=1e-5)

    report = check(net)
    a = np.exp(2j * np.pi / 3)
    assert (report["buses"], report["partial_buses"]) == (3, 1)
    assert report["unbalance_percent"] == pytest.approx(
        100 * abs(at @ [1, a * a, a]) / abs(at @ [1, a, a * a]), abs=0.01)


def test_unbalanced_source_voltage_is_reproduced(phasors):
    wanted = np.array([1.0, 1.02 * np.exp(-1j * np.radians(121)), 0.99 * np.exp(1j * np.radians(119))])
    np.testing.assert_allclose(phasors(feeder(voltage=wanted)[0].finish())["source"], wanted, atol=1e-4)


# ---- builder ------------------------------------------------------------------------


def test_overhead_matrices_match_ieee13_configuration_601():
    phase = dict(r_ohm_per_km=0.1859 / MILE, gmr_m=0.0313 * FT, radius_m=0.927 / 24 * FT)
    neutral = dict(r_ohm_per_km=0.592 / MILE, gmr_m=0.00814 * FT, radius_m=0.563 / 24 * FT)
    # Phase order in the published matrix is A, B, C with the spacing B-A-C-N.
    z, y = overhead_matrices([
        Conductor(x_m=2.5 * FT, y_m=28 * FT, **phase), Conductor(x_m=0, y_m=28 * FT, **phase),
        Conductor(x_m=7 * FT, y_m=28 * FT, **phase), Conductor(x_m=4 * FT, y_m=24 * FT, **neutral),
    ], f_hz=60, rho_ohmm=100)
    z, y = kron_reduce(z, y, 3)
    expected_z = np.array([[0.3465 + 1.0179j, 0.1560 + 0.5017j, 0.1580 + 0.4236j],
                           [0.1560 + 0.5017j, 0.3375 + 1.0478j, 0.1535 + 0.3849j],
                           [0.1580 + 0.4236j, 0.1535 + 0.3849j, 0.3414 + 1.0348j]])
    expected_b = np.array([[6.2998, -1.9958, -1.2595], [-1.9958, 5.9597, -0.7417], [-1.2595, -0.7417, 5.6386]])
    assert np.abs(z * MILE - expected_z).max() < 0.004
    np.testing.assert_allclose(y.imag * 1e6 * MILE, expected_b, atol=0.01)


def test_loads_behind_an_open_switch_are_switched_off_with_a_warning():
    build, end = feeder()
    island = build.bus("island", 4.16)
    build.switch("tie", end, island, (1, 2, 3), closed=False)
    build.load("lost", island, (1,), 0, 0.25, 0.1)
    with pytest.warns(ConversionWarning, match=r"0\.25 MW"):
        net = build.finish()
    assert not net["bus"].loc[island].in_service.any()
    assert list(net["asymmetric_load"].in_service) == [True, True, True, False]
    assert check(net)["solved"]


def test_a_load_on_a_missing_phase_is_an_error():
    build, _ = feeder()
    lateral = build.bus("lateral", 4.16, phases=(2,))
    build.load("stray", lateral, (1,), 0, 0.1, 0)
    with pytest.raises(ConversionError, match="stray.*no phase 1"):
        build.finish()


def test_voltage_dependent_loads_are_held_with_a_warning():
    with pytest.warns(ConversionWarning, match=r"0\.6 MW of voltage-dependent load"):
        net = feeder(voltage_dependent=True)[0].finish()
    assert check(net)["load_mw"] == pytest.approx(0.6)


def test_isolated_star_point_blocks_zero_sequence_current(phasors):
    def zero_sequence(connection):
        build, end = feeder()
        low = build.bus("low", 0.48)
        build.transformer("bank", end, low, connection, "d", 30, 1.0, 4.16, 0.48, 1.0, 0.5)
        return abs(phasors(build.finish())["end"].sum()) / 3
    isolated = zero_sequence("y")
    assert isolated > 0.002
    assert zero_sequence("yn") < isolated / 2


def test_a_neutral_without_a_ground_path_is_grounded_with_a_warning():
    build, end = feeder()
    far = build.bus("far", 4.16, neutral_ohm=None)
    build.switch("link", end, far, (1, 2, 3))
    build.load("far load", far, (1, 2, 3), 0, 0.01, 0)
    with pytest.warns(ConversionWarning, match="no path to ground at far"):
        net = build.finish()
    assert net["bus"].at[(far, 0), "grounded"]


# ---- formats ------------------------------------------------------------------------


def test_unknown_files_and_options_are_refused(tmp_path):
    with pytest.raises(ConversionError, match="2000-2003"):
        convert(tmp_path / "model.accdb")
    with pytest.raises(ConversionError, match=r"cannot recognise.*cyme \(\.db"):
        convert(tmp_path / "model.xyz")
    with pytest.raises(ConversionError, match="not found"):
        convert(tmp_path / "absent.m")
    with pytest.raises(ConversionError, match="network does not apply to matpower"):
        convert(FEEDER, network="F1")


def test_a_network_pickle_keeps_its_phases_and_loses_its_voltage_dependence(tmp_path, phasors):
    net = feeder()[0].finish()
    expected = phasors(net)
    path = save(net, tmp_path / "plain.pkl")
    np.testing.assert_allclose(phasors(convert(path)), expected, atol=1e-12)
    net["asymmetric_load"]["const_z_percent_p"] = [0.0, 100.0, 0.0]
    with pytest.warns(ConversionWarning, match=r"0\.2 MW in asymmetric_load"):
        held = convert(save(net, tmp_path / "zip.pkl"))
    np.testing.assert_allclose(phasors(held), expected, atol=1e-12)
    (tmp_path / "text.pkl").write_text("not a pickle")
    with pytest.raises(ConversionError, match="not a readable network pickle"):
        convert(tmp_path / "text.pkl")


# ---- command line -------------------------------------------------------------------


def test_command_line_converts_checks_and_writes(tmp_path):
    """As a user runs it: in a fresh process, without anything on the path."""
    source = tmp_path / "feeder.m"
    source.write_bytes(FEEDER.read_bytes())
    run = [sys.executable, "-m", "networks.converter", str(source)]
    done = subprocess.run(run, cwd=REPOSITORY, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    assert "6 of 6 buses supplied" in done.stdout and "load 0.570 MW" in done.stdout
    assert "split equally" in done.stderr
    assert len(load_smartds(tmp_path / "feeder.pkl").inj_fr) == 15
    again = subprocess.run(run, cwd=REPOSITORY, capture_output=True, text=True, check=False)
    assert again.returncode == 2 and "already exists" in again.stderr


def test_command_line_reports_errors_without_writing(tmp_path, capsys):
    target = tmp_path / "net.pkl"
    assert cli.main([str(tmp_path / "absent.m"), str(target)]) == 2
    assert "not found" in capsys.readouterr().err
    assert cli.main([str(FEEDER), str(tmp_path / "no folder" / "out.pkl")]) == 2
    assert "folder does not exist" in capsys.readouterr().err
    source = save(feeder()[0].finish(), tmp_path / "source.pkl")
    before = source.read_bytes()
    assert cli.main([str(source), str(source)]) == 2
    assert "overwrite the input" in capsys.readouterr().err
    assert source.read_bytes() == before and not target.exists()


def test_a_network_that_does_not_solve_is_only_written_on_request(tmp_path, capsys):
    build, end = feeder()
    build.load("too much", end, (1,), 0, 500, 0)
    source, target = save(build.finish(), tmp_path / "source.pkl"), tmp_path / "net.pkl"
    assert cli.main([str(source), str(target)]) == 1
    assert "Nothing was written" in capsys.readouterr().err and not target.exists()
    assert cli.main([str(source), str(target), "--no-check"]) == 0
    assert target.exists()
