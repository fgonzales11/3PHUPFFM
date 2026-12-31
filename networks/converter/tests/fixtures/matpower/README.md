# MATPOWER test fixtures

Used by `networks/converter/tests/test_balanced.py` and `test_converter.py`.

Every case here was written for PowerCAD's tests, with its own data. None is
copied from MATPOWER: per MATPOWER's LICENSE, the case files distributed with
MATPOWER are not covered by its BSD license, so they are not kept in this
repository. Do not add them, or cases from other sources, unless their licence
allows redistribution.

| File | What it exercises |
| --- | --- |
| `powercad_feeder.m` | Radial 12.66 kV feeder entered in kW and ohms, rescaled by MATLAB code after the data (`idx_bus`/`idx_brch` constants, indexed assignment, arithmetic) |
| `powercad_mixed_voltage.m` | 132/33 kV case: `bus_name`, an off-nominal transformer, a phase shifter, a tapless branch between voltage levels, two units at one bus, an out-of-service branch, a startup cost |
| `powercad_dcline.m` | `dcline` with loss coefficients, `dclinecost`, generator capability-curve columns, angle limits, rateB/rateC, piecewise-linear costs |
| `powercad_v1.m` | Version 1 case format (separate output variables), `areas`, piecewise-linear and polynomial costs |

`powercad_mixed_voltage.m` has a 3 degree phase shifter, which 3PHUPFFM cannot
represent, so its conversion is refused.
