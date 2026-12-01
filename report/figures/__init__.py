"""
The article's figures, one module per figure.

Each figure is a module in this package named for what it shows
(group_specificity.py, not figure_two.py, because figure numbers
change while the article is written and the manuscript's \\includegraphics
maps the number to the name). A module defines two functions:

    def data(dirs) -> pd.DataFrame
        The table the figure plots, read from the dataset's tables, measures
        and model inputs in data/<dataset>/ and the estimates in
        results/estimates/ through the readers in _common.py (the stimulus
        glyphs come from the client's SVGs). Nothing is aggregated or re-indexed
        here beyond what the figure needs to draw; an aggregate that a
        model also uses belongs in preprocessing, and a bootstrap interval
        over games comes from report.bootstrap. A module whose panels the
        SI draws again on a subset of games also takes `restriction`, the
        name of a rerun of stats/primary/robustness.R (RESTRICTIONS in
        _common.py); the runner itself always calls data(dirs).

    def plot(df: pd.DataFrame) -> matplotlib.figure.Figure | dict[str, Figure]
        The figure, drawn from that table alone with the palette, labels
        and sizes of report.plot_style and nothing of its own. A figure
        assembled by hand from separate panels returns a dict instead, one
        figure per panel keyed by what the panel shows.

The runner (`uv run python -m report.figures --dataset full`, or `make
figures`) calls both for every module and saves the figure as
results/plots/<name>.pdf, or each panel of a dict as
results/plots/<name>_<key>.pdf. The PDFs are the panels the author
assembles into the article's figures in Illustrator; `make sync` copies
the exports in figures/paper_files/, not these, into the manuscript's
project.

The runner also keeps results/plots/index.csv, one row per panel, for
tracing a panel back to the code and the data: the panel's file, the module
that draws it, the data files the module read while it ran (noted by the
readers in _common.py), and whether the Illustrator document of the article's
figures links the panel (`linked_panels()`). The exports do not say which
figure a panel is in, so the index does not either.

Tests: report/test_figures.py, report/test_figure_common.py
"""

from __future__ import annotations

import csv
import importlib
import os
import pkgutil
import re
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from preprocessing.dataset_paths import DEFAULT_DATASET, PROJECT_ROOT
from report.plot_style import apply_style

INDEX_FILE = "index.csv"
INDEX_COLUMNS = ["panel", "module", "reads", "linked"]
PAPER_FIGURES = PROJECT_ROOT / "figures" / "paper_files"  # the Illustrator exports the manuscript includes
# In an export's metadata: a file the Illustrator document links, and when the export was saved
LINKED_FILE = re.compile(rb"<stRef:filePath>[^<]*results/plots/([^<]+?\.pdf)</stRef:filePath>")
SAVED_AT = re.compile(rb"<xmp:MetadataDate>([^<]+)</xmp:MetadataDate>")


def figure_names() -> list[str]:
    """The figure modules in this package, in name order (private modules excluded)."""
    package_dir = Path(__file__).parent
    return sorted(
        info.name for info in pkgutil.iter_modules([str(package_dir)]) if not info.name.startswith("_")
    )


def save_figure(fig, name: str, figures_dir: Path) -> Path:
    """Save a figure as <name>.pdf in figures_dir, and close it."""
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    pdf = figures_dir / f"{name}.pdf"
    # The tight bounding box counts an x label's height but not its width (a y label's width but not its
    # height), so a label longer than its axis is cut unless it is named in full.
    labels = [label for ax in fig.axes for label in (ax.xaxis.label, ax.yaxis.label) if label.get_text()]
    # Trimmed to what the figure draws with a thin pad, for placing in Illustrator, which also covers the
    # glyph overshoot matplotlib's text metrics leave out; no creation date in the PDF, so an unchanged figure
    # is byte-identical from run to run.
    fig.savefig(pdf, metadata={"CreationDate": None}, bbox_inches="tight", pad_inches=0.05,
                bbox_extra_artists=fig.get_default_bbox_extra_artists() + labels)
    plt.close(fig)
    return pdf


def run_figure(module, dirs) -> Path | list[Path]:
    """Build one figure module's table and figure for a dataset and save the figure.

    Returns the PDF written, or the list of PDFs when the module's plot()
    returns a dict of panels. A module that sets FOLDER writes into that
    subfolder of the plots directory (the confirmatory tests, the SI's panels on the three-group games).
    """
    name = module.__name__.rsplit(".", 1)[-1]
    df = module.data(dirs)
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{name}.data() must return a DataFrame, not {type(df).__name__}")
    result = module.plot(df)
    out = Path(dirs.plots) / getattr(module, "FOLDER", "")
    if isinstance(result, dict):
        return [save_figure(fig, f"{name}_{key}", out) for key, fig in result.items()]
    return save_figure(result, name, out)


def run_figures(dirs, names: list[str] | None = None) -> list[Path]:
    """Run every figure module (or the named ones) for a dataset; returns the files written."""
    apply_style()
    selected = names or figure_names()
    unknown = sorted(set(selected) - set(figure_names()))
    if unknown:
        raise SystemExit(f"Error: no figure module named {', '.join(unknown)} in report/figures/")
    from report.figures._common import FILES_READ

    written, drawn = [], {}
    for name in selected:
        module = importlib.import_module(f"report.figures.{name}")
        already_read = len(FILES_READ)
        pdfs = run_figure(module, dirs)
        pdfs = pdfs if isinstance(pdfs, list) else [pdfs]
        drawn[name] = (pdfs, FILES_READ[already_read:])
        for pdf in pdfs:
            print(f"Wrote {pdf}")
            written.append(pdf)
    if not written:
        print("No figure modules selected; nothing written.")
        return written
    print(f"Wrote {write_index(dirs, drawn)}")
    return written


def linked_panels(exports_dir: Path = PAPER_FIGURES) -> set[str] | None:
    """The panels the Illustrator document of the article's figures links, as paths under results/plots/.

    Each export in figures/paper_files/ lists in its metadata the files the
    whole document linked when the export was saved, not those of its own
    figure, so the list of the most recently saved export is the document's
    current one. None when no export carries such a list.
    """
    latest = None
    for pdf in sorted(Path(exports_dir).glob("*.pdf")):
        content = pdf.read_bytes()
        links = {link.decode() for link in LINKED_FILE.findall(content)}
        saved = [datetime.fromisoformat(when.decode()) for when in SAVED_AT.findall(content)]
        if links and saved and (latest is None or max(saved) > latest[0]):
            latest = (max(saved), links)
    return latest[1] if latest else None


def write_index(dirs, drawn: dict[str, tuple[list[Path], list[Path]]]) -> Path:
    """Write results/plots/index.csv from the modules just drawn, each with its PDFs and the data files it read.

    One row per panel, in panel order. The rows of the modules not drawn in
    this run are kept, and those of a module that no longer exists are
    dropped. `linked` is yes or no for the full sample, whose panels the
    Illustrator document links, and empty for any other dataset.
    """
    index = Path(dirs.plots) / INDEX_FILE
    rows = []
    if index.exists():
        with index.open(newline="") as f:
            kept = set(figure_names()) - set(drawn)
            rows = [row for row in csv.DictReader(f) if Path(row["module"]).stem in kept]
    for name, (pdfs, files) in drawn.items():
        reads = "; ".join(sorted({os.path.relpath(file, PROJECT_ROOT) for file in files}))
        for pdf in pdfs:
            rows.append({"panel": Path(pdf).relative_to(dirs.plots).as_posix(), "module": f"report/figures/{name}.py", "reads": reads})
    linked = linked_panels() if dirs.name == DEFAULT_DATASET else None
    for row in rows:
        row["linked"] = "" if linked is None else "yes" if row["panel"] in linked else "no"
    rows.sort(key=lambda row: row["panel"])
    with index.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=INDEX_COLUMNS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return index
