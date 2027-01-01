"""pymomview: the results file of a pymom run and its interactive HTML viewer (WP-V1; Q253,
Q259, Q260). A separate package: pymom does not import it. Presentation only, no register
entries; it uses only the public pymom functions `mom.Mesh`, `mom.cell_currents` and
`ports.loaded_currents`.

The results file (`pymomview.results`) needs NumPy only; the viewer (`pymomview.html`) needs
plotly, the optional extra `viewer` (`uv sync --extra viewer`).
"""

from pymomview.results import Results, read_results, write_results

__all__ = ["Results", "read_results", "write_results"]
