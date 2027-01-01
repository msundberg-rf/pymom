"""The HTML viewer of a results file (WP-V1 Sec. 4.3; Q253, Q258, Q260): one self-contained
HTML file (plotly with its JavaScript inlined; works offline) with three pages:

1. S-parameters: |S_jk| in dB and the phase in degrees against frequency (every entry
   selectable in the legend), and a Smith chart of S_kk;
2. Mesh: the cells of each level as outlines, the ports marked, a level selector, and the
   reports of the settings key "reported" (RF Sec. 3.1), each with its frequency;
3. Current: per cell sqrt(|J_x|^2 + |J_y|^2) from `pymom.mom.cell_currents` with alpha = X I,
   I = `pymom.ports.loaded_currents(z, Z_0, e_k)` (port k driven by 1 V, every port loaded by
   Z_0: the S-parameter setting, Q258 (a)); colour scale linear or dB relative to the maximum
   of the frame (one frequency and one port, all levels); frequency slider, port and level
   selectors. Each cell is drawn as its own rectangle.

A de-embedded results file (WP-07e-1v Sec. 4.2, Q292 (a); spec/formats/results-file.md
Sec. 2.2, 3.2) changes the page: a second header line names the reference planes; the
S-parameter page and the Smith chart show S_D (the raw S under "raw S11", ..., hidden until
selected); the mesh page marks each port's reference plane, feed-line cells and coupling cells
(D109) and lists the reports; a fourth page "De-embedding" shows the calibration of each kind of
feed line (values shown, not judged, D24); the current page carries a note that it shows the
whole circuit with its feed lines, not de-embedded.

Computes nothing but `cell_currents`, `loaded_currents` and plotting coordinates (dB, degrees,
and for the Smith chart the normalised impedance (1 + S_kk) / (1 - S_kk) that plotly's Smith
axes take). Presentation only: no register entry.
"""

import html
import json
import math

import numpy as np
import plotly.colors
import plotly.graph_objects as go
import plotly.io as pio

from pymom import mom, ports
from pymomview._ports import _label, _report, _s_label

DB_FLOOR = -40.0
"""Lower end of the dB colour scale of the current page, dB relative to the frame maximum
(presentation only; not an accuracy setting)."""
COLOURSCALE = plotly.colors.sequential.Viridis
"""Colour scale of the current page (presentation only)."""

_MM = 1.0e3

_PLANE_COLOUR = "#2a9d8f"
"""Colour of the reference planes on the mesh page (presentation only)."""
_FEED_COLOUR = "#e76f51"
"""Colour of the feed-line cell outlines on the mesh page (presentation only)."""
_COUPLING_COLOUR = "rgba(233,196,106,0.6)"
"""Fill colour of the coupling cells (D109) on the mesh page (presentation only)."""

_CURRENT_NOTE = ("Current of the whole circuit including the feed lines, ports driven at the "
                "line ends (not de-embedded)")
"""The note line of the current page of a de-embedded results file (WP-07e-1v Sec. 4.2)."""


def _port_names(count):
    """Port labels P1 ... PM (`_ports._label`, D113). Serves `write_html`."""
    return [_label(m) for m in range(count)]


def _s_traces(fig, f_ghz, matrices, prefix, shown):
    """The |S_jk| (dB) and phase traces of `matrices` (F, M, M) into the two panels of `fig`,
    named `prefix` + S11, ...; `shown` decides which entries are visible (others
    "legendonly"). Serves `_s_figure`."""
    count = matrices.shape[1]
    for j in range(count):
        for k in range(count):
            name = prefix + _s_label(j, k, count)
            values = matrices[:, j, k]
            magnitude = np.abs(values)
            db = [20.0 * math.log10(v) if v > 0.0 else None for v in magnitude]
            phase = np.degrees(np.angle(values))
            visible = True if shown(j, k) else "legendonly"
            fig.add_trace(go.Scatter(x=f_ghz, y=db, mode="lines+markers", name=name,
                                     legendgroup=name, visible=visible), row=1, col=1)
            fig.add_trace(go.Scatter(x=f_ghz, y=phase, mode="lines+markers", name=name,
                                     legendgroup=name, visible=visible, showlegend=False),
                          row=2, col=1)


def _s_figure(results):
    """|S_jk| (dB) and phase (degrees) against frequency, one legend entry per S_jk (shared
    by both panels). Visible by default S_pp for every port and S_p1 for every p >= 2 (S11,
    S22, ..., S21, S31, ...); every other entry legend only (WP-V1-07d-fix 4.1 item 1). For a
    de-embedded file this holds for S_D, and the raw S under "raw S11", ... is legend only.
    Serves `write_html`."""
    from plotly.subplots import make_subplots

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=("|S| (dB)", "phase of S (degrees)"))
    f_ghz = results.freqs / 1.0e9
    if results.deembedding is None:
        _s_traces(fig, f_ghz, results.s, "", lambda j, k: j == k or k == 0)
        title = f"S-parameters, Z_0 = {results.z0:g} Ohm"
    else:
        _s_traces(fig, f_ghz, results.s_d, "", lambda j, k: j == k or k == 0)
        _s_traces(fig, f_ghz, results.s, "raw ", lambda j, k: False)
        title = f"S-parameters at the reference planes (de-embedded), Z_0 = {results.z0:g} Ohm"
    fig.update_xaxes(title_text="f (GHz)", row=2, col=1)
    fig.update_yaxes(title_text="dB", row=1, col=1)
    fig.update_yaxes(title_text="degrees", row=2, col=1)
    fig.update_layout(height=700, title=f"{title} (click a legend entry to show or hide it)")
    return fig


def _smith_figure(results):
    """Smith chart of S_kk for every port; for a de-embedded file S_D,kk and the raw S_kk as
    "raw S11", ... (legend only). Serves `write_html`."""
    fig = go.Figure()
    f_ghz = results.freqs / 1.0e9
    if results.deembedding is None:
        sets = [(results.s, "", True)]
    else:
        sets = [(results.s_d, "", True), (results.s, "raw ", "legendonly")]
    for matrices, prefix, visible in sets:
        _smith_traces(fig, f_ghz, matrices, prefix, visible)
    title = ("Smith chart of S_kk" if results.deembedding is None
             else "Smith chart of S_kk at the reference planes (de-embedded)")
    fig.update_layout(height=600, title=f"{title} (Z_0 = {results.z0:g} Ohm)")
    return fig


def _smith_traces(fig, f_ghz, matrices, prefix, visible):
    """The Smith-chart traces of the diagonal of `matrices` (F, M, M), named `prefix` + S11,
    .... Serves `_smith_figure`."""
    count = matrices.shape[1]
    for k in range(count):
        gamma = matrices[:, k, k]
        real, imag = [], []
        for g in gamma:
            if g == 1.0:
                real.append(None)
                imag.append(None)
            else:
                zn = (1.0 + g) / (1.0 - g)
                real.append(float(zn.real))
                imag.append(float(zn.imag))
        fig.add_trace(go.Scattersmith(real=real, imag=imag, mode="lines+markers",
                                      name=prefix + _s_label(k, k, count),
                                      text=[f"{f:.6g} GHz" for f in f_ghz],
                                      hoverinfo="text+name", visible=visible))


def _levels(results):
    """The levels z of the cells, ascending. Serves `write_html`."""
    return sorted({cell[4] for cell in results.mesh.cells})


def _outline(cell):
    """x and y (mm) of the closed outline of a cell. Serves `_mesh_figure`, `_current_figure`."""
    x0, y0, x1, y1 = (v * _MM for v in cell[:4])
    return [x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0]


def _port_trace(results, z, names):
    """The ports on level z (their z_p) as markers. Serves `_mesh_figure`, `_current_figure`."""
    rows = [(m, p) for m, p in enumerate(results.ports) if p[3] == z]
    return go.Scatter(x=[p[0] * _MM for _, p in rows], y=[p[1] * _MM for _, p in rows],
                      mode="markers+text", text=[names[m] for m, _ in rows],
                      textposition="top right", name="ports",
                      marker=dict(size=11, color="#d1495b", symbol="x"))


def _mesh_figure(results, z, names):
    """The cells of level z as outlines (one trace, gaps between cells), the ports marked.
    Serves `write_html`."""
    xs, ys = [], []
    cells = [c for c in results.mesh.cells if c[4] == z]
    for cell in cells:
        ox, oy = _outline(cell)
        xs += ox + [None]
        ys += oy + [None]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="#4a6fa5", width=1),
                             name="cells", hoverinfo="skip"))
    if results.deembedding is not None:
        for trace in _deembed_traces(results, z):
            fig.add_trace(trace)
    fig.add_trace(_port_trace(results, z, names))
    fig.update_layout(title=f"Mesh, level z = {z * _MM:g} mm: {len(cells)} cells",
                      xaxis=dict(title="x (mm)", scaleanchor="y"), yaxis=dict(title="y (mm)"),
                      height=650)
    return fig


def _outlines(cells):
    """x and y (mm) of the outlines of `cells`, separated by None. Serves `_deembed_traces`."""
    xs, ys = [], []
    for cell in cells:
        ox, oy = _outline(cell)
        xs += ox + [None]
        ys += oy + [None]
    return xs, ys


def _deembed_traces(results, z):
    """The de-embedding marks of level z on the mesh page (WP-07e-1v Sec. 4.2): per port with
    a feed line its coupling cells filled ("coupled to P1 (d_c = ... mm)"), its feed-line cells
    outlined ("feed line P1") and its reference plane as a segment across the feed line at
    `plane` on `axis`, from the smallest to the largest across coordinate of the feed-line
    cells ("plane P1"); port labels by `_ports._label` (D113). Serves `_mesh_figure`."""
    cells = results.mesh.cells
    traces = []
    for p, entry in enumerate(results.deembedding["ports"]):
        if entry is None:
            continue
        name = _label(p)
        near = [cells[k] for k in entry["coupling"] if cells[k][4] == z]
        if near:
            xs, ys = _outlines(near)
            traces.append(go.Scatter(x=xs, y=ys, mode="lines", fill="toself",
                                     fillcolor=_COUPLING_COLOUR,
                                     line=dict(color=_COUPLING_COLOUR, width=1),
                                     name=f"coupled to {name} (d_c = {entry['d_c'] * _MM:g} mm)",
                                     hoverinfo="name"))
        line = [cells[k] for k in entry["cells"]]
        if not line or line[0][4] != z:
            continue
        xs, ys = _outlines(line)
        traces.append(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=_FEED_COLOUR, width=2),
                                 name=f"feed line {name}", hoverinfo="name"))
        plane = entry["plane"] * _MM
        if entry["axis"] == "x":
            low, high = min(c[1] for c in line) * _MM, max(c[3] for c in line) * _MM
            px, py = [plane, plane], [low, high]
        else:
            low, high = min(c[0] for c in line) * _MM, max(c[2] for c in line) * _MM
            px, py = [low, high], [plane, plane]
        traces.append(go.Scatter(x=px, y=py, mode="lines",
                                 line=dict(color=_PLANE_COLOUR, width=4),
                                 name=f"plane {name}", hoverinfo="name"))
    return traces


def _direction(entry):
    """The direction of a port's feed line ("+x", "-x", "+y", "-y") from the sign of
    plane - end on its axis. Serves `_deembed_header`."""
    return ("+" if entry["plane"] > entry["end"] else "-") + entry["axis"]


def _deembed_header(results):
    """The second header line of a de-embedded file: per port its feed line, L and plane, or
    "without feed line"; port labels by `_ports._label` (D113). Serves `write_html`."""
    record = results.deembedding
    parts = []
    for p, entry in enumerate(record["ports"]):
        if entry is None:
            parts.append(f"{_label(p)} without feed line")
            continue
        kind = record["kinds"][entry["kind"]]
        length = kind["length_cells"] * kind["cell_length"]
        parts.append(f"{_label(p)} feed line {_direction(entry)}, L = {kind['length_cells']} "
                     f"cells = {length * _MM:g} mm, plane {entry['axis']} = "
                     f"{entry['plane'] * _MM:g} mm")
    return ("de-embedded to the reference planes (SOC, port-excitation.md Sec. 4.6): "
            + "; ".join(parts))


def _deembed_reports(results):
    """The report lines of the mesh page of a de-embedded file: the record's `reported`
    strings (port numbers through `_ports._report`, D113), then per port with a feed line
    "P1: n cells within d_c (D109)". Serves `write_html`."""
    record = results.deembedding
    lines = [_report(r) for r in record["reported"]]
    for p, entry in enumerate(record["ports"]):
        if entry is not None:
            lines.append(f"{_label(p)}: {len(entry['coupling'])} cells within d_c (D109)")
    return lines


def _complex_text(pair):
    """A stored complex `[re, im]` as text, None as "none". Serves `_deembed_page`."""
    return "none" if pair is None else f"{complex(pair[0], pair[1]):.6g}"


def _value_text(value):
    """A stored number as text (6 significant digits), None as "none". Serves
    `_deembed_page`."""
    return "none" if value is None else f"{value:.6g}"


def _table(header, rows):
    """An HTML table; every cell escaped. Serves `_deembed_page`."""
    head = "".join(f"<th>{html.escape(str(h))}</th>" for h in header)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in row) + "</tr>"
                   for row in rows)
    return f'<table class="values"><tr>{head}</tr>{body}</table>'


def _points_at(results, kind_index):
    """Per frequency of the run, the stored calibration point of the kind at exactly that
    frequency (`write_results` stores exactly one per kind and frequency, RF Sec. 5 items 4
    and 6), or None if the record has none (only for a file pymom did not write; the
    De-embedding page then fails). Serves `_deembed_page`."""
    cals = [c for c in results.deembedding["calibrations"] if c["kind"] == kind_index]
    out = []
    for f in results.freqs:
        found = [pt for c in cals for pt in c["points"] if pt["freq"] == float(f)]
        out.append(found[0] if found else None)
    return out


def _line_figure(results, kind_index, points):
    """Re eps_eff of line 1 and line 2 and (second y axis) Re Z_c of both against f;
    unavailable points left out. Serves `_deembed_page`."""
    from plotly.subplots import make_subplots

    f_ghz = results.freqs / 1.0e9
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    for key, label, second in (("eps_eff", "Re eps_eff", False), ("z_c", "Re Z_c (Ohm)", True)):
        for line in ("line_1", "line_2"):
            values = []
            for pt in points:
                value = None if pt is None or pt[line] is None else pt[line][key]
                values.append(None if value is None else value[0])
            fig.add_trace(go.Scatter(x=f_ghz, y=values, mode="lines+markers",
                                     name=f"{label}, {line.replace('_', ' ')}"),
                          secondary_y=second)
    fig.update_xaxes(title_text="f (GHz)")
    fig.update_yaxes(title_text="Re eps_eff", secondary_y=False)
    fig.update_yaxes(title_text="Re Z_c (Ohm)", secondary_y=True)
    fig.update_layout(height=420, title=f"kind {kind_index + 1}: check-line parameters")
    return fig


def _check_figure(results, kind_index, points):
    """delta_gamma, delta_Z (self-check) and asymmetry_z, asymmetry_i (box) against f, log y;
    missing values left out. Serves `_deembed_page`."""
    f_ghz = results.freqs / 1.0e9
    fig = go.Figure()
    for name, part, key in (("delta_gamma", "self_check", "delta_gamma"),
                            ("delta_Z", "self_check", "delta_z"),
                            ("asymmetry_z", "box", "asymmetry_z"),
                            ("asymmetry_i", "box", "asymmetry_i")):
        values = []
        for pt in points:
            value = None if pt is None or pt[part] is None else pt[part][key]
            values.append(value if value is not None and value > 0.0 else None)
        fig.add_trace(go.Scatter(x=f_ghz, y=values, mode="lines+markers", name=name))
    fig.update_xaxes(title_text="f (GHz)")
    fig.update_yaxes(type="log", title_text="relative value")
    fig.update_layout(height=420, title=f"kind {kind_index + 1}: self-check and box asymmetry "
                      "(shown, not judged, D24)")
    return fig


def _json_text(value):
    """A stored settings object as compact JSON text. Serves `_deembed_page`."""
    return json.dumps(value, sort_keys=True)


def _deembed_page(results, add):
    """The body of the "De-embedding" page (WP-07e-1v Sec. 4.2): per kind its title, the two
    figures and the tables of its calibrations and of its points at the run's frequencies;
    below all kinds per frequency `condition` and `asymmetry` and the record's settings.
    Values are shown, not judged (D24); port labels by `_ports._label`, report strings through
    `_ports._report` (D113). `add` turns a figure into its HTML. Serves
    `write_html`."""
    record = results.deembedding
    parts = []
    for i, kind in enumerate(record["kinds"]):
        users = [_label(p) for p, e in enumerate(record["ports"]) if e and e["kind"] == i]
        across = kind["cells_across"]
        title = (f"kind {i + 1}: W = {kind['width'] * _MM:g} mm, {across} "
                 f"{'cell' if across == 1 else 'cells'} across, \u0394 = "
                 f"{kind['cell_length'] * _MM:g} mm, L = {kind['length_cells']} cells, "
                 f"z_p = {kind['z_p'] * _MM:g} mm, ports {', '.join(users)}")
        parts.append(f"<h4>{html.escape(title)}</h4>")
        points = _points_at(results, i)
        parts.append(add(_line_figure(results, i, points), f"deembed-lines-{i}"))
        parts.append(add(_check_figure(results, i, points), f"deembed-checks-{i}"))
        for n, cal in enumerate(c for c in record["calibrations"] if c["kind"] == i):
            error = cal["scale_error"]
            rows = [
                ("L", f"{round(cal['length'] / kind['cell_length'])} cells = "
                      f"{cal['length'] * _MM:g} mm"),
                ("f_max", f"{cal['f_max'] / 1e9:.6g} GHz"),
                ("n_g", _value_text(cal["n_g"])),
                ("f_s", "none" if cal["f_s"] is None else f"{cal['f_s'] / 1e9:.6g} GHz"),
                ("d - 1 at f_s", "none" if error is None else
                 f"{_complex_text(error)}, |d - 1| = {abs(complex(error[0], error[1])):.3g}"),
                ("feed_cells", cal["feed_cells"]),
                ("settings", _json_text(cal["settings"])),
                ("scale check reported",
                 "; ".join(_report(r) for r in cal["scale_reported"]) or "none"),
            ]
            parts.append(f"<div>calibration {n + 1} of kind {i + 1}</div>"
                         + _table(("quantity", "value"), rows))
        rows = []
        for f, pt in zip(results.freqs, points):
            check = pt["self_check"] or {}
            shift = check.get("shift")

            def gain(line):
                return "none" if line is None or line["gain"] is None else str(line["gain"])

            rows.append((f"{f / 1e9:.6g}", _value_text(check.get("beta_ell_1")),
                         "none" if shift is None
                         else f"{abs(complex(shift[0], shift[1])) * _MM:.4g}",
                         gain(pt["line_1"]), gain(pt["line_2"]),
                         "; ".join(_report(r) for r in pt["half_wave"]) or "none",
                         "; ".join(_report(r) for r in pt["reported"]) or "none"))
        parts.append(_table(("f (GHz)", "\u03b2\u2113_1", "|s| (mm)", "gain line 1",
                             "gain line 2", "half_wave (D108)", "reported"), rows))
    rows = [(f"{f / 1e9:.6g}", f"{c:.6g}", f"{a:.3g}")
            for f, c, a in zip(results.freqs, record["condition"], record["asymmetry"])]
    parts.append("<h4>De-embedded circuit</h4>")
    parts.append(_table(("f (GHz)", "cond(A - Z_M C)", "|Z_D - Z_D^T| / |Z_D|"), rows))
    parts.append(f"<div>settings of the de-embedding (D50): "
                 f"{html.escape(_json_text(record['settings']))}</div>")
    return "".join(parts)


def _current_figure(results, z, names, members):
    """The cells of level z as filled rectangles (one trace per cell, its colour set by the
    page script), a marker trace at the centroids carrying the colour bar and the hover
    values, and the ports. Serves `write_html`."""
    fig = go.Figure()
    cells = results.mesh.cells
    for p in members:
        ox, oy = _outline(cells[p])
        fig.add_trace(go.Scatter(x=ox, y=oy, mode="lines", fill="toself",
                                 line=dict(color="rgba(80,80,80,0.6)", width=0.5),
                                 fillcolor="#cccccc", hoverinfo="skip", showlegend=False))
    cx = [0.5 * (cells[p][0] + cells[p][2]) * _MM for p in members]
    cy = [0.5 * (cells[p][1] + cells[p][3]) * _MM for p in members]
    fig.add_trace(go.Scatter(x=cx, y=cy, mode="markers", showlegend=False,
                             marker=dict(size=4, color=[0.0] * len(members), cmin=0.0, cmax=1.0,
                                         colorscale=COLOURSCALE, showscale=True, opacity=0.0,
                                         colorbar=dict(title="|J| (A/m)")),
                             text=[""] * len(members), hoverinfo="text"))
    fig.add_trace(_port_trace(results, z, names))
    fig.update_layout(title=f"|J_s| per cell, level z = {z * _MM:g} mm",
                      xaxis=dict(title="x (mm)", scaleanchor="y"), yaxis=dict(title="y (mm)"),
                      height=650)
    return fig


def _cell_magnitudes(results):
    """|J_s| per cell, shape (F, M, number of cells): for frequency f and port k,
    sqrt(|J_x|^2 + |J_y|^2) of `mom.cell_currents(mesh, X_f I)` with I =
    `ports.loaded_currents(z_f, Z_0 1, e_k)` (Q258 (a)). A frequency and port whose loaded
    solve or current evaluation fails (ValueError, `numpy.linalg.LinAlgError`) gets nan in
    every cell; the second result lists those (f, k, message) (WP-V1 Sec. 10 item 4).
    Returns (magnitudes, failures). Serves `write_html` (the current page)."""
    count_f, count_m = results.z.shape[0], results.z.shape[1]
    out = np.zeros((count_f, count_m, len(results.mesh.cells)))
    failures = []
    loads = np.full(count_m, results.z0)
    for f in range(count_f):
        for k in range(count_m):
            drive = np.zeros(count_m)
            drive[k] = 1.0
            try:
                current = ports.loaded_currents(results.z[f], loads, drive)
                alpha = results.x[f] @ current
                j = mom.cell_currents(results.mesh, alpha)
            except (ValueError, np.linalg.LinAlgError) as err:
                out[f, k] = np.nan
                failures.append((f, k, str(err)))
                continue
            out[f, k] = np.sqrt(np.abs(j[:, 0]) ** 2 + np.abs(j[:, 1]) ** 2)
    return out, failures


def _settings_reports(results):
    """The report lines of the settings key "reported" (RF Sec. 3.1, U3 (b)): per string
    "<f/1e9 :.6g> GHz: <string>", the string through `_ports._report` (D113), ordered by
    frequency, then as stored. No other key or string is searched. Returns None if no frequency
    has a string (the key absent everywhere, or its lists empty; WP-V1-07d-fix 4.1 item 2,
    draft 3). Serves `write_html` (the mesh page)."""
    pairs = [(float(freq), settings["reported"])
             for freq, settings in zip(results.freqs, results.settings)
             if "reported" in settings]
    if not pairs:
        return None
    lines = []
    for freq, strings in sorted(pairs, key=lambda pair: pair[0]):
        for text in strings:
            lines.append(f"{freq / 1.0e9:.6g} GHz: {_report(text)}")
    if not lines:
        return None
    return lines


_STYLE = """
body { font-family: sans-serif; margin: 0 1em; }
.tabs button { font-size: 1em; padding: 0.4em 1em; margin-right: 0.3em; }
.tabs button.active { background: #4a6fa5; color: white; }
.page { display: none; } .page.active { display: block; }
.controls { margin: 0.6em 0; } .controls label { margin-right: 1.2em; }
.report { font-size: 0.9em; color: #7a4b00; }
.failed { font-size: 0.9em; color: #b00020; }
table.values { border-collapse: collapse; margin: 0.5em 0 1em 0; font-size: 0.9em; }
table.values td, table.values th { border: 1px solid #bbb; padding: 0.2em 0.5em; }
"""

_SCRIPT = """
function showPage(name) {
  document.querySelectorAll('.page').forEach(function (p) {
    p.classList.toggle('active', p.id === 'page-' + name); });
  document.querySelectorAll('.tabs button').forEach(function (b) {
    b.classList.toggle('active', b.dataset.page === name); });
  document.querySelectorAll('#page-' + name + ' .js-plotly-plot').forEach(function (d) {
    if (d.offsetParent !== null) { Plotly.Plots.resize(d); } });
  if (name === 'current') { drawCurrent(); }
}
function showLevel(page, value) {
  document.querySelectorAll('.' + page + '-level').forEach(function (d) {
    d.style.display = (d.dataset.level === value) ? 'block' : 'none'; });
  document.querySelectorAll('.' + page + '-level .js-plotly-plot').forEach(function (d) {
    if (d.offsetParent !== null) { Plotly.Plots.resize(d); } });
  if (page === 'current') { drawCurrent(); }
}
function hexToRgb(h) {
  return [parseInt(h.substr(1, 2), 16), parseInt(h.substr(3, 2), 16), parseInt(h.substr(5, 2), 16)];
}
function colourAt(t) {
  var stops = VIEW.colours, n = stops.length - 1;
  t = Math.min(1, Math.max(0, t));
  var i = Math.min(n - 1, Math.floor(t * n)), u = t * n - i;
  var a = hexToRgb(stops[i]), b = hexToRgb(stops[i + 1]);
  return 'rgb(' + [0, 1, 2].map(function (c) { return Math.round(a[c] + u * (b[c] - a[c])); }).join(',') + ')';
}
function drawCurrent() {
  var f = parseInt(document.getElementById('freq').value);
  var k = parseInt(document.getElementById('port').value);
  var db = document.getElementById('scale').value === 'db';
  document.getElementById('freq-label').textContent = (VIEW.freqs[f] / 1e9).toPrecision(6) + ' GHz';
  var values = VIEW.j[f][k], top = 0, failed = values.some(function (v) { return v === null; });
  values.forEach(function (v) { if (v !== null && v > top) { top = v; } });
  VIEW.levels.forEach(function (level, n) {
    var div = document.getElementById('current-plot-' + n);
    if (div.offsetParent === null) { return; }
    var members = VIEW.members[n], colours = [], marks = [], text = [];
    members.forEach(function (p) {
      var v = values[p], shown;
      if (v === null) { colours.push('#ffffff'); marks.push(null);
        text.push('cell ' + p + '<br>no value: the loaded solve failed'); return; }
      if (db) { shown = (v > 0 && top > 0) ? Math.max(VIEW.dbFloor, 20 * Math.log10(v / top)) : VIEW.dbFloor; }
      else { shown = v; }
      var t = db ? (shown - VIEW.dbFloor) / (-VIEW.dbFloor) : (top > 0 ? v / top : 0);
      colours.push(colourAt(t)); marks.push(shown);
      text.push('cell ' + p + '<br>|J| = ' + v.toPrecision(4) + ' A/m' +
                (top > 0 && v > 0 ? '<br>' + (20 * Math.log10(v / top)).toFixed(1) + ' dB' : ''));
    });
    var cmin = db ? VIEW.dbFloor : 0, cmax = db ? 0 : (top > 0 ? top : 1);
    var idx = members.map(function (_, i) { return i; });
    Plotly.restyle(div, {fillcolor: colours}, idx);
    Plotly.restyle(div, {'marker.color': [marks], 'marker.cmin': cmin, 'marker.cmax': cmax,
      'marker.colorbar.title.text': db ? '|J| (dB re max)' : '|J| (A/m)', text: [text]},
      [members.length]);
    Plotly.relayout(div, {title: {text: '|J_s| per cell, level z = ' + VIEW.levelMm[n] +
      ' mm, ' + (VIEW.freqs[f] / 1e9).toPrecision(6) + ' GHz, port ' + VIEW.ports[k] +
      ' driven by 1 V, all ports loaded by ' + VIEW.z0 + ' Ohm; ' +
      (failed ? 'NO VALUES: the loaded solve failed' : 'max ' + top.toPrecision(4) + ' A/m')}});
  });
}
"""


def _figure_div(fig, div_id, first):
    """The HTML of one figure; the plotly JavaScript inlined with the first one. Serves
    `write_html`."""
    return pio.to_html(fig, full_html=False, include_plotlyjs=True if first else False,
                       div_id=div_id, config={"responsive": True})


def write_html(results, path):
    """Write the viewer page of `results` (a `pymomview.results.Results`) to `path`: one
    self-contained HTML file (plotly inlined, no network access needed). A frequency and port
    whose loaded solve fails shows no current (nan, null in the page) and is marked on the
    current page; the other pages are written as usual."""
    names = _port_names(results.z.shape[1])
    levels = _levels(results)
    level_mm = [f"{z * _MM:g}" for z in levels]
    members = [[p for p, c in enumerate(results.mesh.cells) if c[4] == z] for z in levels]
    magnitudes, failures = _cell_magnitudes(results)
    reports = _settings_reports(results)

    first = True

    def add(fig, div_id):
        nonlocal first
        out = _figure_div(fig, div_id, first)
        first = False
        return out

    s_div = add(_s_figure(results), "s-plot")
    smith_div = add(_smith_figure(results), "smith-plot")
    mesh_divs = [add(_mesh_figure(results, z, names), f"mesh-plot-{n}")
                 for n, z in enumerate(levels)]
    current_divs = [add(_current_figure(results, z, names, members[n]), f"current-plot-{n}")
                    for n, z in enumerate(levels)]
    deembedded = results.deembedding is not None
    deembed_div = _deembed_page(results, add) if deembedded else ""

    def level_select(page):
        options = "".join(f'<option value="{n}">{level_mm[n]} mm</option>'
                          for n in range(len(levels)))
        return (f'<label>level <select onchange="showLevel(\'{page}\', this.value)">{options}'
                "</select></label>")

    def level_blocks(page, divs):
        return "".join(f'<div class="{page}-level" data-level="{n}" style="display:'
                       f'{"block" if n == 0 else "none"}">{div}</div>'
                       for n, div in enumerate(divs))

    meta = results.meta
    span = (f"({results.freqs.min() / 1e9:.6g} ... {results.freqs.max() / 1e9:.6g} GHz)"
            if len(results.freqs) else "(none)")
    header = (f"{len(results.mesh.cells)} cells, {len(results.mesh.rooftops)} rooftops, "
              f"{len(names)} ports, {len(results.freqs)} frequencies {span}; "
              f"pymom {meta.get('pymom_version')}, commit {meta.get('git_commit')}, "
              f"{meta.get('date')}")
    failed_html = "".join(
        f'<div class="failed">no current at {results.freqs[f] / 1e9:.6g} GHz, port '
        f'{names[k]} driven: the loaded solve failed ({html.escape(message)})</div>'
        for f, k, message in failures)
    report_html = ("".join(f'<div class="report">{html.escape(r)}</div>' for r in reports)
                   if reports is not None
                   else '<div class="report">no reports in the settings</div>')
    header_html = f"<div>{html.escape(header)}</div>"
    tab_html, page_html, note_html = "", "", ""
    if deembedded:
        header_html += f"<div>{html.escape(_deembed_header(results))}</div>"
        report_html += "".join(f'<div class="report">{html.escape(r)}</div>'
                               for r in _deembed_reports(results))
        tab_html = ('<button data-page="deembed" onclick="showPage(\'deembed\')">De-embedding'
                    "</button>\n")
        page_html = (f'<div id="page-deembed" class="page"><h3>De-embedding</h3>{deembed_div}'
                     "</div>\n")
        note_html = f'<div class="report">{html.escape(_CURRENT_NOTE)}</div>'
    port_options = "".join(f'<option value="{m}">{names[m]}</option>' for m in range(len(names)))
    view = {"freqs": [float(f) for f in results.freqs], "ports": names,
            "z0": f"{results.z0:g}", "levels": [float(z) for z in levels], "levelMm": level_mm,
            "members": members,
            "j": [[[None if math.isnan(v) else v for v in row] for row in per_f]
                  for per_f in magnitudes.tolist()],
            "colours": list(COLOURSCALE),
            "dbFloor": DB_FLOOR}
    page = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>pymom results</title>
<style>{_STYLE}</style></head>
<body>
<h2>pymom results</h2>
{header_html}
<div class="tabs">
<button data-page="s" class="active" onclick="showPage('s')">S-parameters</button>
<button data-page="mesh" onclick="showPage('mesh')">Mesh</button>
<button data-page="current" onclick="showPage('current')">Current</button>
{tab_html}</div>
<div id="page-s" class="page active"><h3>S-parameters</h3>{s_div}{smith_div}</div>
<div id="page-mesh" class="page"><h3>Mesh</h3>{report_html}
<div class="controls">{level_select('mesh')}</div>{level_blocks('mesh', mesh_divs)}</div>
<div id="page-current" class="page"><h3>Current</h3>{note_html}{failed_html}
<div class="controls">
<label>frequency <input type="range" id="freq" min="0" max="{len(results.freqs) - 1}" value="0"
 step="1" oninput="drawCurrent()"> <span id="freq-label"></span></label>
<label>port driven <select id="port" onchange="drawCurrent()">{port_options}</select></label>
<label>scale <select id="scale" onchange="drawCurrent()"><option value="linear">linear</option>
<option value="db">dB re max</option></select></label>
{level_select('current')}
</div>{level_blocks('current', current_divs)}</div>
{page_html}<script>var VIEW = {json.dumps(view)};{_SCRIPT}</script>
</body></html>
"""
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(page)
