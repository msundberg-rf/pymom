"""Port numbering for people (spec/conventions.md Sec. 9, D113): pymom and the results file
number ports by their 0-based index p; what a person reads shows them 1-based. These private
functions are the one translation layer, used by the pages of `pymomview.html.write_html` and the
Touchstone comment lines (`pymomview.touchstone.write_touchstone`, `pymomview.__main__.main`).
Presentation only: no register entry.
"""

import re


def _label(p):
    """The label of port index p: "P<p+1>" (D113). Serves `pymomview.html.write_html` (port
    names, header line, mesh page, De-embedding page)."""
    return f"P{p + 1}"


def _port(p):
    """Port index p in running text: "port <p+1>" (D113). Serves `pymomview.__main__.main`
    (the Touchstone comment lines of `_deembed_comments`) and
    `pymomview.touchstone.write_touchstone` (the `port k:` lines of `_header`)."""
    return f"port {p + 1}"


def _s_label(j, k, count):
    """Trace name of S_jk for port indices j, k (D113): "S<j+1><k+1>", or "S<j+1>,<k+1>" when
    `count` (the number of ports) is above 9. Serves `pymomview.html.write_html` (S page and
    Smith chart)."""
    return f"S{j + 1}{k + 1}" if count <= 9 else f"S{j + 1},{k + 1}"


def _report(text):
    """A report string for people (D113 item 3): every "port <p>: " in it (p the 0-based
    index as a decimal integer, a word boundary before "port"), at its start or after a prefix
    such as "standard: ", becomes "port <p+1>: "; "report 3: " and "port 3 x" are not touched,
    and a string without such a part is returned unchanged. Serves `pymomview.html.write_html`
    (the reports of the mesh and De-embedding pages) and `pymomview.touchstone.write_touchstone`
    (the report lines of `_header`)."""
    return re.sub(r"\bport (\d+): ", lambda m: f"port {int(m.group(1)) + 1}: ", text)
