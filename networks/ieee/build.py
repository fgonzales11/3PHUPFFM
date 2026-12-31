"""Convert an IEEE test feeder to the pickle that the demo shows. Run from the repository root:

    PYTHONPATH=model:. model/.venv/bin/python networks/ieee/build.py SOURCE networks/ieee/ieee13.pkl

The files hold drawing coordinates in units of their own, or degrees. They become x and y in km here.
"""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from networks.converter import check, convert
from threephupffm.smartds import export_network


def positions(net):
    """x and y in km for every bus, from its lower left corner."""
    given = net["bus_geodata"][["x", "y"]].astype(float).dropna()
    line = net["line"].groupby(level=0).first()
    if (given.x.abs() <= 180).all() and (given.y.abs() <= 90).all():                # degrees
        given = given * [111.32 * np.cos(np.radians(given.y.mean())), 111.32]
    else:                                     # scaled so that lines are as long as they are drawn
        ends = line[line.from_bus.isin(given.index) & line.to_bus.isin(given.index)]
        drawn = np.hypot(*(given.loc[ends.from_bus].to_numpy() - given.loc[ends.to_bus].to_numpy()).T)
        given = given * ends.length_km[drawn > 0].sum() / drawn.sum()
    known = {int(bus): tuple(xy) for bus, xy in zip(given.index, (given - given.min()).round(5).to_numpy())}
    near = defaultdict(list)
    links = [*zip(line.from_bus, line.to_bus), *zip(net["switch"].bus, net["switch"].element)]
    for _, rows in net["trafo1ph"].groupby(level=0):
        ends = rows.index.get_level_values("bus").unique()
        links += [(ends[0], other) for other in ends[1:]]
    for a, b in links:
        near[a].append(b)
        near[b].append(a)
    reached = list(known)
    for bus in reached:                       # grows while it is read: buses that the file does not place
        for other in near[bus]:
            if other not in known:
                known[other] = known[bus]
                reached.append(other)
    return pd.DataFrame.from_dict(known, orient="index", columns=["x", "y"]).sort_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__.partition("\n")[0])
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    net = convert(args.source)
    report = check(net)
    if not report["solved"]:
        raise SystemExit(report["reason"])
    net["bus_geo"] = positions(net)
    export_network(net, args.output, keep=("bus_geo",))
    print(report)


if __name__ == "__main__":
    main()
