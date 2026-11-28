"""Paths shared by the experiment scripts and their command-line inputs."""

from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
RUNS = HERE / "runs"
RESULTS = HERE / "results"


def input_path(value):
    """Accept explicit paths and the former flat names of published inputs."""
    path = Path(value)
    if path.exists() or path.parent.resolve() != HERE:
        return path
    for root in (RUNS, RESULTS):
        for topic in root.iterdir():
            candidate = topic / path.name
            if candidate.is_file():
                return candidate
    return path


def communication_outputs(override=None):
    """Return the table and figure directories, honoring a single export directory."""
    tables = override or RESULTS / "communication"
    figures = override or HERE / "figures" / "communication"
    for directory in (tables, figures):
        directory.mkdir(parents=True, exist_ok=True)
    return tables, figures
