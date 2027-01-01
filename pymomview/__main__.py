"""Command line: `python -m pymomview results.npz [--open]` writes `results.html` next to the
results file and prints the Windows command that opens it from WSL (Q253); `--open` runs it.
`python -m pymomview results.npz --touchstone [--z]` writes instead the Touchstone 1.0 file
`results.s<M>p` of S (and with `--z` also `results_z.s<M>p` of the normalised Z) next to the
results file, with the file's z0, ports and settings (WP-07d Sec. 4). The files, names and
comment lines are those of spec/formats/touchstone.md Sec. 1 and 3: for a de-embedded results
file the files hold S_D and Z_D / z0; `--raw` writes the raw S and Z / z0 instead, to
`results_raw.s<M>p` and `results_raw_z.s<M>p` (WP-07e-1v Sec. 4.3, Q293 (a)).
"""

import argparse
import pathlib
import shlex
import subprocess
import sys

from pymomview.results import read_results


def main(argv=None):
    """Entry point; returns the exit status."""
    parser = argparse.ArgumentParser(prog="python -m pymomview",
                                     description="Write the HTML viewer of a pymom results "
                                     "file next to it, or with --touchstone its Touchstone 1.0 "
                                     "file(s).")
    parser.add_argument("results", help="the results file (.npz) written by "
                        "pymomview.write_results")
    parser.add_argument("--open", action="store_true",
                        help="open the page in the Windows browser (explorer.exe, WSL)")
    parser.add_argument("--touchstone", action="store_true",
                        help="write the Touchstone 1.0 file results.s<M>p of S instead of the "
                        "HTML page")
    parser.add_argument("--z", action="store_true",
                        help="with --touchstone: also write results_z.s<M>p, Z normalised to z0")
    parser.add_argument("--raw", action="store_true",
                        help="with --touchstone on a de-embedded results file: write the raw S "
                        "(and with --z Z / z0), ports at the feed-line ends, to "
                        "results_raw.s<M>p (results_raw_z.s<M>p) instead of the de-embedded "
                        "ones")
    args = parser.parse_args(argv)
    source = pathlib.Path(args.results)
    if args.z and not args.touchstone:
        parser.error("--z needs --touchstone")
    if args.raw and not args.touchstone:
        parser.error("--raw needs --touchstone")
    if args.touchstone:
        if args.open:
            parser.error("--open writes the HTML page; it does not go with --touchstone")
        return _touchstone(parser, source, args.z, args.raw)
    from pymomview.html import write_html

    target = source.with_suffix(".html")
    write_html(read_results(source), target)
    command = f'explorer.exe "$(wslpath -w {shlex.quote(str(target))})"'
    print(f"wrote {target}")
    print(command)
    if args.open:
        # explorer.exe returns 1 even on success; its status is not checked.
        subprocess.run(["bash", "-c", command], check=False)
    return 0


def _ascii_name(name):
    """`name` with every character outside printable US-ASCII written as its Python escape
    (e.g. "\\xe9"), for the comment that names the results file (TS21 p. 4 rule 2). Serves
    `_touchstone`."""
    return "".join(c if " " <= c <= "~" else ascii(c)[1:-1] for c in name)


def _deembed_comments(results):
    """The comment lines of spec/formats/touchstone.md Sec. 3 item 6 for S_D / Z_D: the
    de-embedding line, then per port its reference plane and feed line or "no feed line"
    (port numbers by `_ports._port`, D113). Serves `_touchstone`."""
    from pymomview._ports import _port
    from pymomview.touchstone import _number

    record = results.deembedding
    lines = ["de-embedded to the reference planes (SOC, port-excitation.md Sec. 4.6)"]
    for p, entry in enumerate(record["ports"]):
        if entry is None:
            lines.append(f"{_port(p)}: no feed line (port at the filament)")
            continue
        kind = record["kinds"][entry["kind"]]
        sign = "+" if entry["plane"] > entry["end"] else "-"
        length = kind["length_cells"] * kind["cell_length"]
        lines.append(f"{_port(p)}: reference plane {entry['axis']} = {_number(entry['plane'])} m, "
                     f"feed line {sign}{entry['axis']}, L = {kind['length_cells']} cells = "
                     f"{_number(length)} m")
    return lines


def _touchstone(parser, source, with_z, raw):
    """Write the Touchstone files of spec/formats/touchstone.md Sec. 1 next to the results file
    `source`; returns the exit status. Without de-embedding: `<name>.s<M>p` (S) and, if
    `with_z`, `<name>_z.s<M>p` (Z / z0). A de-embedded file: the same names hold S_D and
    Z_D / z0; with `raw` instead `<name>_raw.s<M>p` and `<name>_raw_z.s<M>p` of the raw Z.
    Refuses (parser error, nothing written) `raw` on a file without de-embedding and a target
    that is the results file itself. Serves `main`."""
    from pymomview.touchstone import write_touchstone

    results = read_results(source)
    count_m = results.z.shape[1]
    comments = [f"from the results file {_ascii_name(source.name)}"]
    if results.deembedding is None:
        if raw:
            parser.error("the results file holds no de-embedding; omit --raw")
        z, suffix = results.z, ""
    elif raw:
        z, suffix = results.z, "_raw"
        comments.append("not de-embedded: ports at the feed-line ends")
    else:
        z, suffix = results.z_d, ""
        comments += _deembed_comments(results)
    targets = [(source.with_name(f"{source.stem}{suffix}.s{count_m}p"), "S")]
    if with_z:
        targets.append((source.with_name(f"{source.stem}{suffix}_z.s{count_m}p"), "Z"))
    for target, _ in targets:
        if target.resolve() == source.resolve():
            parser.error(f"the Touchstone file {target} would overwrite the results file; "
                         f"rename the results file (e.g. to .npz)")
    for target, kind in targets:
        write_touchstone(target, results.freqs, z, z0=results.z0, kind=kind,
                         comments=tuple(comments), ports=results.ports,
                         settings=results.settings, meta=results.meta)
        print(f"wrote {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
