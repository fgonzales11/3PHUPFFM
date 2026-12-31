"""Command line: ``python -m networks.converter INPUT [OUTPUT.pkl]``."""

import argparse
from pathlib import Path
import sys
import warnings

from threephupffm.smartds import export_network

from . import FORMATS, ConversionError, ConversionWarning, check, convert


def _parser():
    parser = argparse.ArgumentParser(
        prog="python -m networks.converter",
        description="Convert a network model to a pickle that 3PHUPFFM loads.",
        epilog="Input formats: " + "; ".join(f"{name} ({', '.join(suffixes)})"
                                             for name, (suffixes, _) in FORMATS.items()))
    parser.add_argument("input", type=Path, help="file to read, or a folder with the files of one CIM model or CYME text export")
    parser.add_argument("output", type=Path, nargs="?", help="pickle to write (default: beside the input)")
    parser.add_argument("--format", choices=sorted(FORMATS), help="input format (default: from the file suffix)")
    parser.add_argument("--no-check", action="store_true", help="write the network even if its power flow fails")
    reader = parser.add_argument_group("options for some formats")
    reader.add_argument("--frequency", type=float, metavar="HZ",
                        help="matpower, cyme, cim: nominal frequency (default: 60; for cim the frequency stated in "
                             "the file, or else 60 for a feeder and 50 for CGMES)")
    reader.add_argument("--base-kv", type=float, metavar="KV",
                        help="matpower, psse: voltage of buses without a base voltage")
    reader.add_argument("--network", help="cyme: feeder to read when the study holds several")
    reader.add_argument("--load-model", metavar="ID", help="cyme: LoadModelId to use when the study holds several")
    reader.add_argument("--load-year", metavar="YEAR", help="cyme: load year to use when the study holds several")
    reader.add_argument("--source-impedance", action="store_true", default=None,
                        help="cyme: put the study's source impedance behind the source instead of holding the "
                             "operating voltage at its node")
    return parser


def main(argv=None):
    """Return 0, 1 if the network does not solve (nothing is written) or 2 for any other error."""
    options = vars(_parser().parse_args(argv))
    source, target, format, no_check = (options.pop(key) for key in ("input", "output", "format", "no_check"))
    options = {key: value for key, value in options.items() if value is not None}
    try:
        if target is None:
            target = source.with_suffix(".pkl")
            if target.exists():
                raise ConversionError(f"{target} already exists; name the output file to overwrite it")
        elif not target.absolute().parent.is_dir():
            raise ConversionError(f"{target}: its folder does not exist")
        elif target.exists() and source.exists() and target.samefile(source):
            raise ConversionError(f"{target}: the output would overwrite the input")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("ignore")
            warnings.simplefilter("always", ConversionWarning)
            net = convert(source, format, **options)
        for message in dict.fromkeys(str(item.message) for item in caught):
            print(f"warning: {message}", file=sys.stderr)
        report = check(net)
        if not report["solved"] and not no_check:
            print(f"error: {report['reason']}. Nothing was written; use --no-check to write the network anyway.",
                  file=sys.stderr)
            return 1
        export_network(net, target, keep=("bus_geodata",))
    except (ConversionError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(f"wrote {target}")
    if report["solved"]:
        print(f"{report['buses']} of {len(net['bus'].index.unique(0))} buses supplied, "
              f"{report['partial_buses']} of them without all three phases; "
              f"voltage unbalance up to {report['unbalance_percent']:.2f} %")
        print(f"load {report['load_mw']:.3f} MW / {report['load_mvar']:.3f} Mvar, generation "
              f"{report['generation_mw']:.3f} MW; voltages {report['vm_min_pu']:.4f} (bus {report['vm_min_bus']}) "
              f"to {report['vm_max_pu']:.4f} pu")
    else:
        print(f"warning: {report['reason']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
