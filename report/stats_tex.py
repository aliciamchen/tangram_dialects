"""
Statistics as LaTeX macros.

Numbers reach the manuscript only as `\\newcommand` macros in the files of
results/macros/, which `make sync` copies into the Overleaf project
where main.tex reads them with `\\input`. Two writers produce them:
report/inferential.py formats the model estimates (checks, primary and
secondary) and report/descriptives.py the descriptive statistics (overview,
exploratory and survey). Both use this module, so every file has the same
header (the writer, then the git commit and dataset it was written from), the
same line format, the same rule that a macro name is letters only (so
`\\primaryNGames` is fine and `\\primaryN2` is not) and the same refusal of
duplicate names. `check_unique_names()` reads every file in a stats
directory, whoever wrote it, and reports a name defined in more than one
file, because main.tex reads all of them together. For the full sample a
writer also refuses to drop a macro the existing file defines unless it is run
with `--allow-removed` (`refuse_removed_names()`), so a renamed estimates row
cannot remove a number from the manuscript without anyone noticing.

Beside the macro files the writers keep index.csv, one row per macro, for
tracing a number in the article back to the code: the macro, its value, its
file, and where the value comes from. For an inferential macro that is the
estimates table in results/estimates/, the row of it (or "summary over rows"
for a count or a mean the writer takes over several) and the R script that
wrote the table, read from the estimates manifest; for a descriptive macro it
is the function of report/descriptives.py that computed it. The writers say
where a value comes from as they build it, in a `Macros`, so the index cannot
name a source the code did not read.

Usage:
    from report.stats_tex import fmt_stat, stats_file, write_stats_files
    macros = {"overviewNGames": 120, "overviewAccuracy": fmt_stat(0.8123)}
    write_stats_files({stats_file("overview", dirs): macros}, source="report/descriptives.py", dataset=dirs.name)

Tests: report/test_stats_tex.py
"""

from __future__ import annotations

import csv
import functools
import json
import math
import os
import re
from collections.abc import Mapping
from pathlib import Path

from preprocessing.dataset_paths import DEFAULT_DATASET, PROJECT_ROOT, dataset_dirs
from preprocessing.provenance import git_commit

NAME_PATTERN = re.compile(r"^[A-Za-z]+$")
MACRO_PATTERN = re.compile(r"\\newcommand\{\\([A-Za-z]+)\}")

INDEX_FILE = "index.csv"
INDEX_COLUMNS = ["macro", "value", "file", "computed_by", "estimates", "row"]


# ── Where a value comes from ─────────────────────────────────


class Macros(dict):
    """Macro names and values, as a writer builds them, with where each value comes from.

    `sources` holds, for every name the writer could place, either the
    estimates table and row the value was read from (`estimates`, `row`) or
    the function that computed it (`function`). A `source` given here applies
    to every name of `macros` that has none of its own; update() keeps the
    sources of another Macros, and a plain dict or an assignment brings none.
    """

    def __init__(self, macros: Mapping[str, object] | None = None, source: Mapping[str, str] | None = None):
        super().__init__()
        self.sources: dict[str, dict[str, str]] = {}
        if macros is not None:
            self.update(macros)
        if source:
            for name in self:
                self.sources.setdefault(name, dict(source))

    def update(self, macros: Mapping[str, object]) -> None:
        super().update(macros)
        self.sources.update(getattr(macros, "sources", {}))


def computes_macros(function):
    """Mark a function that returns macros: the index names it as what computed each of them that has no source yet."""
    label = f"{os.path.relpath(function.__code__.co_filename, PROJECT_ROOT)}: {function.__name__}()"

    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        return Macros(function(*args, **kwargs), source={"function": label})

    return wrapper


def macro_text(value) -> str:
    """A macro's value as it is written: its string, or nothing for a missing value (None or NaN)."""
    return "" if _is_missing(value) else str(value)


def write_macro_index(files: Mapping[Path, Mapping[str, object]], dataset: str | None = None) -> Path:
    """Write the rows of `files` into index.csv beside them, keeping the rows of the other writer's files.

    One row per macro, in file and then macro order (the columns are described
    in the module docstring). `computed_by` is the script the estimates
    manifest names for the macro's table, or the function that computed the
    value; a macro whose writer did not say where it comes from has the three
    source columns empty.
    """
    paths = sorted(Path(path) for path in files)
    index = paths[0].parent / INDEX_FILE
    manifest = dataset_dirs(dataset).estimates / "manifest.json"
    scripts = {name: entry.get("source", "") for name, entry in json.loads(manifest.read_text()).items()} if manifest.exists() else {}
    rows = []
    if index.exists():
        with index.open(newline="") as f:
            rows = [row for row in csv.DictReader(f) if row.get("file") not in {path.name for path in paths}]
    for path in paths:
        macros = files[path]
        sources = getattr(macros, "sources", {})
        for name, value in macros.items():
            source = sources.get(name, {})
            table = source.get("estimates", "")
            rows.append({
                "macro": name,
                "value": macro_text(value),
                "file": path.name,
                "computed_by": scripts.get(table, "") if table else source.get("function", ""),
                "estimates": f"{table}.csv" if table else "",
                "row": source.get("row", ""),
            })
    rows.sort(key=lambda row: row["file"])  # stable, so each file keeps its macro order
    with index.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=INDEX_COLUMNS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} macros to {index}")
    return index


def stats_file(name: str, dirs=None) -> Path:
    """Where a stats file goes: results/macros/<name>.tex.

    The stem is the file's macro prefix, letters only, so the file name and
    the macro names agree. `dirs` is the dataset's DatasetDirs; the active
    dataset when omitted.
    """
    if not NAME_PATTERN.match(name):
        raise ValueError(f"a stats file stem is letters only, not {name!r}")
    return (dirs or dataset_dirs()).macros / f"{name}.tex"


def _is_missing(x) -> bool:
    if x is None:
        return True
    try:
        return isinstance(x, float) and math.isnan(x)
    except TypeError:
        return False


def removed_names(macros: Mapping[str, object], path: Path | str) -> list[str]:
    """The macro names the file at `path` defines that `macros` no longer has, in file order."""
    path = Path(path)
    if not path.exists():
        return []
    return [name for name in stats_tex_names(path) if name not in macros]


def refuse_removed_names(files: Mapping[Path, Mapping[str, object]], dataset: str | None) -> None:
    """Stop when writing `files` would drop a macro from the full sample's results.

    A macro disappears when the estimates row or the table it is written from
    is missing, or when a name changed on either side, and the writers treat a
    missing row as nothing to write. For a trial dataset that is the point;
    for the full sample it would remove a number the manuscript may quote
    without any error, so a name the existing file defines has to be dropped
    on purpose, with `--allow-removed`.
    """
    if dataset != DEFAULT_DATASET:
        return
    lost = {Path(path).name: removed_names(macros, path) for path, macros in files.items()}
    lost = {name: names for name, names in lost.items() if names}
    if lost:
        listing = "; ".join(f"{name}: {', '.join(names)}" for name, names in lost.items())
        raise SystemExit(
            f"Error: nothing was written, because the new macros would drop names the current files define ({listing}). "
            "A macro disappears when its estimates row or table is missing or when a name changed. If the removal is "
            "intended, rerun with --allow-removed (make macros MACRO_ARGS=--allow-removed)."
        )


def add_allow_removed_argument(parser) -> None:
    """Add the writers' shared --allow-removed option to an argparse parser."""
    parser.add_argument(
        "--allow-removed",
        action="store_true",
        help="write the full sample's macro files even when a macro the current files define is no longer written",
    )


def write_stats_files(
    files: Mapping[Path, Mapping[str, object]],
    source: str,
    dataset: str | None = None,
    allow_removed: bool = False,
) -> list[Path]:
    """Write one writer's stats files together, and their rows of index.csv: all of them, or none when one would drop a macro (refuse_removed_names())."""
    if not allow_removed:
        refuse_removed_names(files, dataset)
    written = [write_stats_tex(macros, path, source=source, dataset=dataset) for path, macros in files.items()]
    write_macro_index(files, dataset)
    return written


def write_stats_tex(
    macros: Mapping[str, object],
    path: Path | str,
    source: str = "an analysis script",
    dataset: str | None = None,
) -> Path:
    """Write `macros` as \\newcommand lines under the AUTO-GENERATED header.

    Every name must be letters only and appear once; a missing value (None or
    NaN) is written as an empty macro. The second header line records the git
    commit of the working tree and, when given, the dataset. The two writers
    call this through write_stats_files(), which first refuses to drop a macro
    from the full sample's files.
    """
    names = list(macros)
    bad = [n for n in names if not isinstance(n, str) or not NAME_PATTERN.match(n)]
    if bad:
        raise ValueError(f"LaTeX command names may contain letters only: {', '.join(map(str, bad))}")
    seen, dup = set(), []
    for n in names:
        if n in seen and n not in dup:
            dup.append(n)
        seen.add(n)
    if dup:
        raise ValueError(f"duplicate macro names: {', '.join(dup)}")
    provenance = f"% commit {git_commit()}" + (f", dataset {dataset}" if dataset else "")
    lines = [f"% AUTO-GENERATED by {source} -- do not edit by hand.", provenance]
    for name in names:
        lines.append(f"\\newcommand{{\\{name}}}{{{macro_text(macros[name])}}}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    print(f"Wrote {len(names)} macros to {path}")
    return path


def stats_tex_names(path: Path | str) -> list[str]:
    """The macro names a stats file defines, in file order."""
    return MACRO_PATTERN.findall(Path(path).read_text())


def check_unique_names(stats_dir: Path | str | None = None) -> dict[str, list[str]]:
    """Macro names defined in more than one file of a stats directory.

    Returns {name: [file, ...]} for every name that appears in two or more
    files; empty when the files can be \\input together. The active dataset's
    directory when none is given.
    """
    stats_dir = Path(stats_dir) if stats_dir is not None else dataset_dirs().macros
    where: dict[str, list[str]] = {}
    for path in sorted(stats_dir.glob("*.tex")):
        for name in stats_tex_names(path):
            where.setdefault(name, []).append(path.name)
    return {name: files for name, files in where.items() if len(files) > 1}


# ── Formatting ───────────────────────────────────────────────
# The manuscript's conventions for a number, in one place.


def fmt_stat(x, digits: int = 3) -> str:
    """A statistic to a fixed number of decimals; "NA" when missing."""
    if _is_missing(x):
        return "NA"
    return f"{float(x):.{digits}f}"


def fmt_count(n) -> str:
    """A count with the LaTeX-safe thousands separator: 1234 -> 1{,}234."""
    if _is_missing(n):
        return "NA"
    return f"{int(round(float(n))):,}".replace(",", "{,}")


def fmt_df(df) -> str:
    """Degrees of freedom: a whole number as it is, a fractional one (Satterthwaite) to one decimal."""
    if _is_missing(df):
        return "NA"
    x = float(df)
    return f"{x:.0f}" if x == round(x) else f"{x:.1f}"


def fmt_pval(p) -> str:
    """A p-value as the manuscript prints it: "< .001", or three decimals with no leading zero."""
    if _is_missing(p):
        return "NA"
    p = float(p)
    if p < 0.001:
        return "< .001"
    text = f"{p:.3f}"
    return text[1:] if text.startswith("0") else text


def fmt_bf(bf10) -> str:
    """A Bayes factor to two significant digits with no padding: 0.052, 0.18, 1.0, 3.2, 12."""
    if _is_missing(bf10):
        return "NA"
    x = float(f"{float(bf10):.2g}")
    if x >= 10:
        return f"{x:.0f}"
    if x >= 1:
        return f"{x:.1f}"
    if x >= 0.1:
        return f"{x:.2f}"
    if x >= 0.01:
        return f"{x:.3f}"
    return f"{x:.2g}"


def condition_macro_name(condition: str) -> str:
    """A condition id as the CamelCase fragment of a macro name: refer_separated -> ReferSeparated."""
    return "".join(part[:1].upper() + part[1:] for part in str(condition).split("_"))
