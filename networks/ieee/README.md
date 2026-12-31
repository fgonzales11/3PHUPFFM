# IEEE test feeders

Published test feeders of the IEEE PES Test Feeder Working Group as 3PHUPFFM pickles, written by
`build.py` with the readers of `networks/converter`.

| File | Buses | Load | Converted from |
| --- | --- | --- | --- |
| `ieee13.pkl` | 25 | 3.466 MW | CYME study `IEEE_13_node_test_feeder.sxst` |
| `ieee123.pkl` | 225 | 3.490 MW | CYME database `CYMEDB-IEEE123.db` |
| `ieee9500.pkl` | 5,302 | 13.669 MW | CIM100 file `ieee9500bal.xml` (balanced triplex loads) |

CYME puts devices on buses of their own, so the first two have more buses than the feeder has nodes.
The voltages agree with the published power flows: within 0.001 pu at every bus of the 13-node feeder, and within
0.0015 pu on the 123-node feeder except at bus 610. That bus lies behind a delta-delta transformer, where
the voltage to ground is not defined. There is no such comparison for the 9,500-node feeder.

- Loads that depend on their voltage are held at nominal power.
- The regulators of the 13- and 123-node feeders stay on their published taps. The 18 regulators of the
  9,500-node feeder follow their control.
- `bus_geo` holds x and y in km, not a real location.
