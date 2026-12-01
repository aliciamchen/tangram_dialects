"""
The inferential macros: checks.tex, primary.tex and secondary.tex from the
estimates tables the model scripts wrote.

The R scripts in stats/ fit the models and write tidy estimates tables to
results/estimates/ (one row per estimated quantity; the shape is
described in stats/R/tidy.R). This module reads those tables and writes the
three inferential macro files, one per preregistered family, with the macro
names the manuscript uses:

    <prefix>Est, <prefix>Lo, <prefix>Hi, <prefix>P    a planned contrast with
                                                      its 95% interval
    <prefix>Est, <prefix>SE, <prefix>Stat, <prefix>P  a model coefficient or a
                                                      slope, with <prefix>Lo and
                                                      <prefix>Hi where the
                                                      interval is quoted
    <prefix>Stat, <prefix>Df                          a test's t or z with its
                                                      degrees of freedom (a z
                                                      test has no Df)
    <prefix>CohenD, <prefix>CohenDLo, <prefix>CohenDHi
                                                      a standardized difference
                                                      between two conditions
    <prefix>OR, <prefix>ORLo, <prefix>ORHi            a logistic coefficient's
                                                      odds ratio
    <prefix>Stat, <prefix>Df, <prefix>P               a classical test
    <prefix>BF                                        a Bayes factor
    <family>N...                                      a count

A comparison the dataset could not support has no row in its table and so
contributes no macro, which makes an unavailable number fail loudly in LaTeX
rather than read as a result. A Bayes factor whose computation raised a
warning (a sampling problem, or a posterior density at zero that the kernel
estimate and the normal approximation disagree on) is likewise left out,
with a note, because the number is not reliable whatever its size. For the
full sample, a macro the existing file defines cannot disappear this way
unnoticed: the writer stops unless it is run with `--allow-removed`
(report/stats_tex.py). Formatting
every number here, after the models have run, means a change of rounding or
wording costs seconds rather than a refit; the formatting rules themselves are
in report/stats_tex.py. Each macro is written with the estimates table and row
it was read from (`from_row()`, or `from_rows()` for a summary over several
rows), which results/macros/index.csv lists beside the script that wrote the
table.

Usage:
    uv run python -m report.inferential --dataset full

Tests: report/test_inferential.py
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd

from preprocessing.dataset_paths import add_dataset_argument, dataset_dirs
from report.stats_tex import (
    Macros,
    add_allow_removed_argument,
    check_unique_names,
    condition_macro_name,
    fmt_bf,
    fmt_count,
    fmt_df,
    fmt_pval,
    fmt_stat,
    stats_file,
    write_stats_files,
)

SOURCE = "report/inferential.py"


# ── Reading the estimates ────────────────────────────────────


def read_estimates(estimates_dir: Path, name: str) -> pd.DataFrame:
    """The estimates table `name` ("primary/h1_h2") as written, or an empty frame when absent.

    Floats are parsed with the round-trip parser so that a number formats
    exactly as R would format the double it wrote.
    """
    path = Path(estimates_dir) / f"{name}.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, float_precision="round_trip")


class Estimates:
    """The estimates tables of one dataset, read on first use."""

    def __init__(self, estimates_dir: Path):
        self.dir = Path(estimates_dir)
        self._tables: dict[str, pd.DataFrame] = {}

    def table(self, name: str) -> pd.DataFrame:
        """The table `name`, which remembers its name (`attrs`) so that the rows picked from it can say where they are."""
        if name not in self._tables:
            self._tables[name] = read_estimates(self.dir, name)
            self._tables[name].attrs["estimates"] = name
        return self._tables[name]

    def row(self, name: str, **where) -> pd.Series | None:
        """The one row of `name` matching every condition, or None when there is none."""
        return pick_row(self.table(name), **where)


def pick_row(table: pd.DataFrame, **where) -> pd.Series | None:
    """The one row of `table` matching every condition, or None when there is none; the row remembers its table and the conditions."""
    if table.empty:
        return None
    mask = pd.Series(True, index=table.index)
    for column, value in where.items():
        if column not in table.columns:
            return None
        mask &= table[column] == value
    hits = table[mask]
    if hits.empty:
        return None
    if len(hits) > 1:
        raise ValueError(f"{len(hits)} rows match {where}; expected one")
    return located(hits.iloc[0], table, where)


# ── Where a macro's value was read ───────────────────────────
# For results/macros/index.csv (report/stats_tex.py): a row read from an
# estimates table carries the table's name and the column values that pick it
# out, and the macros written from it take that as their source.


def located(row: pd.Series, table: pd.DataFrame, where: dict) -> pd.Series:
    """`row` of `table`, remembering the table's name and the column values in `where` that identify the row."""
    row.attrs = {"estimates": table.attrs.get("estimates", ""), "row": ", ".join(f"{k}={v}" for k, v in where.items())}
    return row


def each_row(table: pd.DataFrame, *keys: str):
    """The rows of an estimates table in file order, each remembering the table and its values of `keys`."""
    for _, row in table.iterrows():
        yield located(row, table, {key: row[key] for key in keys})


def from_row(row: pd.Series, macros: dict) -> Macros:
    """`macros`, with the estimates row they were written from as their source."""
    return Macros(macros, source=row.attrs if row.attrs.get("estimates") else None)


def from_rows(table: pd.DataFrame, macros: dict) -> Macros:
    """`macros` that summarize several rows of an estimates table (a count, a mean), with the table as their source."""
    name = table.attrs.get("estimates")
    return Macros(macros, source={"estimates": name, "row": "summary over rows"} if name else None)


def is_true(series: pd.Series) -> pd.Series:
    """A boolean column as written by R (TRUE/FALSE, blank for NA)."""
    return series.map(lambda v: v is True or str(v).upper() == "TRUE")


def count(x) -> int:
    return int(round(float(x)))


# ── Macro families ───────────────────────────────────────────


def contrast_macros(prefix: str, r: pd.Series | None, digits: int = 3) -> dict:
    """Est, Lo, Hi and P of a contrast row; nothing for a missing row."""
    if r is None:
        return {}
    return from_row(r, {
        f"{prefix}Est": fmt_stat(r["estimate"], digits),
        f"{prefix}Lo": fmt_stat(r["lower"], digits),
        f"{prefix}Hi": fmt_stat(r["upper"], digits),
        f"{prefix}P": fmt_pval(r["p_value"]),
    })


def coef_macros(prefix: str, r: pd.Series | None, digits: int = 3) -> dict:
    """Est, SE, Stat (t or z, two decimals) and P of a coefficient row."""
    if r is None:
        return {}
    return from_row(r, {
        f"{prefix}Est": fmt_stat(r["estimate"], digits),
        f"{prefix}SE": fmt_stat(r["std_error"], digits),
        f"{prefix}Stat": fmt_stat(r["statistic"], 2),
        f"{prefix}P": fmt_pval(r["p_value"]),
    })


def statistic_macros(prefix: str, r: pd.Series | None) -> dict:
    """Stat (t or z, two decimals) of a test row, and Df when the test has finite degrees of freedom (a z test has none)."""
    if r is None or pd.isna(r.get("statistic")):
        return {}
    out = {f"{prefix}Stat": fmt_stat(r["statistic"], 2)}
    df = r.get("df")
    if df is not None and not pd.isna(df) and math.isfinite(float(df)):
        out[f"{prefix}Df"] = fmt_df(df)
    return from_row(r, out)


def cohens_d_macros(prefix: str, r: pd.Series | None) -> dict:
    """CohenD, CohenDLo and CohenDHi of an effect-size row (two decimals); nothing when it was not estimable."""
    if r is None or pd.isna(r.get("d")):
        return {}
    return from_row(r, {
        f"{prefix}CohenD": fmt_stat(r["d"], 2),
        f"{prefix}CohenDLo": fmt_stat(r["CI_low"], 2),
        f"{prefix}CohenDHi": fmt_stat(r["CI_high"], 2),
    })


def interval_macros(prefix: str, r: pd.Series | None, digits: int = 3) -> dict:
    """Lo and Hi of a row's 95% interval; nothing for a missing row or an interval not estimated."""
    if r is None or pd.isna(r.get("lower")) or pd.isna(r.get("upper")):
        return {}
    return from_row(r, {f"{prefix}Lo": fmt_stat(r["lower"], digits), f"{prefix}Hi": fmt_stat(r["upper"], digits)})


def or_macros(prefix: str, r: pd.Series | None) -> dict:
    """OR, ORLo and ORHi of a logistic coefficient row."""
    if r is None or pd.isna(r.get("odds_ratio")):
        return {}
    return from_row(r, {
        f"{prefix}OR": fmt_stat(r["odds_ratio"]),
        f"{prefix}ORLo": fmt_stat(r["or_lower"]),
        f"{prefix}ORHi": fmt_stat(r["or_upper"]),
    })


def htest_macros(prefix: str, r: pd.Series | None) -> dict:
    """Stat (two decimals), Df and P of a test row; Fisher's exact test has only P."""
    if r is None:
        return {}
    out = {}
    if not pd.isna(r["statistic"]):
        out[f"{prefix}Stat"] = fmt_stat(r["statistic"], 2)
    if not pd.isna(r["df"]):
        out[f"{prefix}Df"] = count(r["df"])
    out[f"{prefix}P"] = fmt_pval(r["p_value"])
    return from_row(r, out)


def bf_macro(prefix: str, r: pd.Series | None) -> dict:
    """BF of a Bayes-factor row, unless it was not computed or raised a warning."""
    if r is None or not bool(r["computed"]) or pd.isna(r["bf10"]):
        return {}
    if "warnings" in r.index and isinstance(r["warnings"], str) and r["warnings"].strip():
        print(f"  note: {prefix}BF is not written; its computation warned: {r['warnings']}")
        return {}
    return from_row(r, {f"{prefix}BF": fmt_bf(r["bf10"])})


# ── The three files ──────────────────────────────────────────


def checks_macros(est: Estimates) -> Macros:
    m = Macros()
    trends = est.table("checks/convention_trends")
    length = pick_row(trends, analysis="length")
    accuracy = pick_row(trends, analysis="accuracy")
    adjacent = pick_row(trends, analysis="adjacent_similarity")
    if length is not None:
        m.update(from_row(length, {
            "checksNGamesPooled": count(length["n_games"]),
            "checksNUtterances": fmt_count(length["n_rows"]),
        }))
    if accuracy is not None:
        m.update(from_row(accuracy, {"checksNListenerTrials": fmt_count(accuracy["n_rows"])}))
    for prefix, trend in (("checksLength", length), ("checksAccuracy", accuracy), ("checksAdjacent", adjacent)):
        m.update(coef_macros(prefix, trend))
        m.update(statistic_macros(prefix, trend))
        m.update(interval_macros(prefix, trend))
    m.update(or_macros("checksAccuracy", accuracy))

    gs = est.table("checks/phase1_group_specificity")
    if not gs.empty:
        over_games = {}
        shared = is_true(gs["shared_phase1"])
        finite = gs["coefficient"].notna()
        shared_values = gs.loc[shared & finite, "coefficient"]
        if len(shared_values):
            over_games["checksNGamesGS"] = int(len(shared_values))
            over_games["checksMeanGS"] = fmt_stat(shared_values.mean())
            over_games["checksMedianGS"] = fmt_stat(shared_values.median())
        has_p = gs["p_value"].notna()
        significant = gs["p_value"] < 0.05
        over_games["checksNGamesPerm"] = int(has_p.sum())
        over_games["checksNGamesSigGS"] = int(significant.sum())
        over_games["checksNGamesPermShared"] = int((has_p & shared).sum())
        over_games["checksNGamesSigGSShared"] = int((significant & shared).sum())
        if "singular" in gs.columns:
            over_games["checksNGamesFitGS"] = int(finite.sum())
            over_games["checksNGamesSingularGS"] = int(is_true(gs["singular"]).sum())
        m.update(from_rows(gs, over_games))

    tests = est.table("checks/dropout_and_survey")
    for analysis, prefix in (
        ("dropout_players", "checksDropoutPlayers"),
        ("dropout_games", "checksDropoutGames"),
        ("survey_identification", "checksSurveyIdentification"),
        ("survey_closeness", "checksSurveyCloseness"),
        ("survey_group_language", "checksSurveyGroupLanguage"),
    ):
        m.update(htest_macros(prefix, pick_row(tests, analysis=analysis)))
    return m


def primary_macros(est: Estimates) -> Macros:
    m = Macros()
    gs = est.table("primary/group_specificity")
    if not gs.empty:
        estimable = is_true(gs["estimable"])
        phase1 = set(gs.loc[estimable & (gs["window"] == "phase1_final"), "gameId"])
        phase2 = set(gs.loc[estimable & (gs["window"] == "phase2_final"), "gameId"])
        m.update(from_rows(gs, {
            "primaryNGamesBothEndpoints": len(phase1 & phase2),
            "primaryNGamesPhaseOneEndpoint": len(phase1),
            "primaryNGameWindows": int(len(gs)),
        }))

    # H1 and H2: the equal-weight OLS contrasts, their Bayes factors and the
    # inverse-variance rerun
    h1 = est.row("primary/h1_h2", analysis="h1_h2", term="H1_sep_vs_mixed")
    h2 = est.row("primary/h1_h2", analysis="h1_h2", term="H2_social_vs_mixed")
    if h1 is not None:
        m.update(from_row(h1, {"primaryNGamesHOneTwo": count(h1["n_games"])}))
    m.update(contrast_macros("primaryHOne", h1))
    m.update(contrast_macros("primaryHTwo", h2))
    m.update(statistic_macros("primaryHOne", h1))
    m.update(statistic_macros("primaryHTwo", h2))
    # The unadjusted two-sample d of the game-level estimates, the scale of the sampling plan
    m.update(cohens_d_macros("primaryHOne", est.row("primary/h1_h2_effect_sizes", contrast="refer_separated - refer_mixed")))
    m.update(cohens_d_macros("primaryHTwo", est.row("primary/h1_h2_effect_sizes", contrast="social_mixed - refer_mixed")))
    if h1 is not None:
        m.update(bf_macro("primaryHOne", est.row("primary/bayes_factors", hypothesis="H1")))
        m.update(bf_macro("primaryHTwo", est.row("primary/bayes_factors", hypothesis="H2")))
    m.update(contrast_macros("primaryHOneWls", est.row("primary/h1_h2", analysis="h1_h2_wls", term="H1_sep_vs_mixed")))
    m.update(contrast_macros("primaryHTwoWls", est.row("primary/h1_h2", analysis="h1_h2_wls", term="H2_social_vs_mixed")))

    # H3a
    h3a = est.row("primary/h3a", analysis="h3a")
    if h3a is not None:
        m.update(from_row(h3a, {"primaryNGamesHThreeA": count(h3a["n_games"])}))
    m.update(contrast_macros("primaryHThreeA", h3a))
    m.update(statistic_macros("primaryHThreeA", h3a))
    m.update(cohens_d_macros("primaryHThreeA", est.row("primary/h3a_effect_sizes", contrast="social_first - social_mixed")))
    if h3a is not None:
        m.update(bf_macro("primaryHThreeA", est.row("primary/bayes_factors", hypothesis="H3a")))
    m.update(contrast_macros("primaryHThreeAWls", est.row("primary/h3a", analysis="h3a_wls")))

    # H3b: the rate and the alignment at block 3, reported separately
    h3b_rate = est.row("primary/h3b", analysis="h3b_rate", measure="sbert")
    h3b_block3 = est.row("primary/h3b", analysis="h3b_block3", measure="sbert")
    m.update(contrast_macros("primaryHThreeB", h3b_rate))
    m.update(statistic_macros("primaryHThreeB", h3b_rate))
    m.update(contrast_macros("primaryHThreeBBlockThree", h3b_block3))
    m.update(statistic_macros("primaryHThreeBBlockThree", h3b_block3))

    # H3c: the three description properties (social_first minus social_mixed)
    # Each with its 95% interval (Wald on the log-odds scale for the two
    # logistic models, which also get the odds ratio and its interval)
    h3c_models = (
        ("primaryHThreeCConcrete", "h3c_concreteness"),
        ("primaryHThreeCUnique", "h3c_uniqueness"),
        ("primaryHThreeCFreq", "h3c_word_frequency"),
    )
    for prefix, analysis in h3c_models:
        r = est.row("primary/h3c", analysis=analysis)
        m.update(coef_macros(prefix, r))
        m.update(statistic_macros(prefix, r))
        m.update(interval_macros(prefix, r))
        m.update(or_macros(prefix, r))

    # H4a and H4b: odds-ratio contrasts with their Bayes factors
    h4a = est.row("primary/h4", analysis="h4a")
    m.update(contrast_macros("primaryHFourA", h4a))
    m.update(statistic_macros("primaryHFourA", h4a))
    if h4a is not None:
        m.update(bf_macro("primaryHFourA", est.row("primary/bayes_factors", hypothesis="H4a")))
    h4b = est.row("primary/h4", analysis="h4b")
    m.update(contrast_macros("primaryHFourB", h4b))
    m.update(statistic_macros("primaryHFourB", h4b))
    if h4b is not None:
        m.update(bf_macro("primaryHFourB", est.row("primary/bayes_factors", hypothesis="H4b")))

    # The signal-detection components of H4a, pooled over the social conditions
    sc = est.table("primary/h4_social_components")
    if not sc.empty:
        tot = lambda col: float(sc[col].sum())  # noqa: E731
        m.update(from_rows(sc, {
            "primaryNSocialOpportunities": fmt_count(tot("opportunities")),
            "primaryNSocialInGroup": fmt_count(tot("in_group_opportunities")),
            "primaryNSocialOutGroup": fmt_count(tot("out_group_opportunities")),
            "primarySocialOnTimeRate": fmt_stat(tot("on_time") / tot("scored")),
            "primarySocialHitRate": fmt_stat(
                float((sc["hit_rate"] * sc["in_group_answered"]).sum()) / tot("in_group_answered")
            ),
            "primarySocialFalseAlarmRate": fmt_stat(
                float((sc["false_alarm_rate"] * sc["out_group_answered"]).sum()) / tot("out_group_answered")
            ),
        }))
        # The same two rates within each social condition
        for r in each_row(sc, "condition"):
            cond = condition_macro_name(r["condition"])
            m.update(from_row(r, {
                f"primarySocialHitRate{cond}": fmt_stat(r["hit_rate"]),
                f"primarySocialFalseAlarmRate{cond}": fmt_stat(r["false_alarm_rate"]),
            }))

    # The Jaccard robustness reruns
    m.update(contrast_macros("primaryHOneJaccard", est.row("primary/h1_h2", analysis="h1_h2_jaccard", term="H1_sep_vs_mixed")))
    m.update(contrast_macros("primaryHTwoJaccard", est.row("primary/h1_h2", analysis="h1_h2_jaccard", term="H2_social_vs_mixed")))
    m.update(contrast_macros("primaryHThreeAJaccard", est.row("primary/h3a", analysis="h3a_jaccard")))
    m.update(contrast_macros("primaryHThreeBJaccard", est.row("primary/h3b", analysis="h3b_rate", measure="jaccard")))
    m.update(contrast_macros("primaryHThreeBBlockThreeJaccard", est.row("primary/h3b", analysis="h3b_block3", measure="jaccard")))

    # The sensitivity reruns of the Phase 2 analyses: nothing is written for a
    # restriction that excluded no games, whose results are the primary ones.
    rr = est.table("primary/robustness")
    for restriction, suffix in (("complete_games", "Complete"), ("three_groups", "ThreeGroups")):
        h1r = pick_row(rr, restriction=restriction, analysis="h1_h2", term="H1_sep_vs_mixed")
        if h1r is not None:
            m.update(from_row(h1r, {f"primaryNGames{suffix}": count(h1r["n_games"])}))
        m.update(contrast_macros(f"primaryHOne{suffix}", h1r))
        m.update(contrast_macros(f"primaryHTwo{suffix}", pick_row(rr, restriction=restriction, analysis="h1_h2", term="H2_social_vs_mixed")))
        m.update(contrast_macros(f"primaryHFourA{suffix}", pick_row(rr, restriction=restriction, analysis="h4a")))
        m.update(contrast_macros(f"primaryHFourB{suffix}", pick_row(rr, restriction=restriction, analysis="h4b")))

    # The reruns that keep every game and change the model or the coding: a
    # covariate for the active groups or for the tangram set, group
    # specificity adjusted for description length (H1 and H2 only) and late
    # answers left out instead of scored as incorrect (H4 only). A rerun has a
    # macro for each hypothesis it has a row for.
    for restriction, suffix in (
        ("active_groups", "ActiveGroups"),
        ("tangram_set", "TangramSet"),
        ("length_adjusted", "LengthAdjusted"),
        ("late_arrivals", "LateDropped"),
    ):
        m.update(contrast_macros(f"primaryHOne{suffix}", pick_row(rr, restriction=restriction, analysis="h1_h2", term="H1_sep_vs_mixed")))
        m.update(contrast_macros(f"primaryHTwo{suffix}", pick_row(rr, restriction=restriction, analysis="h1_h2", term="H2_social_vs_mixed")))
        m.update(contrast_macros(f"primaryHFourA{suffix}", pick_row(rr, restriction=restriction, analysis="h4a")))
        m.update(contrast_macros(f"primaryHFourB{suffix}", pick_row(rr, restriction=restriction, analysis="h4b")))

    # The Phase 1 tests refit on the complete games of the two social conditions
    h3a_complete = pick_row(rr, restriction="complete_games", analysis="h3a")
    if h3a_complete is not None:
        m.update(from_row(h3a_complete, {"primaryNGamesSocialComplete": count(h3a_complete["n_games"])}))
    m.update(contrast_macros("primaryHThreeAComplete", h3a_complete))
    m.update(contrast_macros("primaryHThreeBComplete", pick_row(rr, restriction="complete_games", analysis="h3b_rate")))
    m.update(contrast_macros("primaryHThreeBBlockThreeComplete", pick_row(rr, restriction="complete_games", analysis="h3b_block3")))
    for prefix, analysis in h3c_models:
        m.update(contrast_macros(f"{prefix}Complete", pick_row(rr, restriction="complete_games", analysis=analysis)))

    # Per-game fits at a variance boundary
    if not gs.empty and "singular" in gs.columns:
        m.update(from_rows(gs, {"primaryNGameWindowsSingular": int((is_true(gs["singular"]) & is_true(gs["estimable"])).sum())}))
    return m


def secondary_macros(est: Estimates) -> Macros:
    m = Macros()
    m.update(contrast_macros("secondarySemanticSepVsMixed", est.row("secondary/semantic_change", term="sep_gt_mixed")))
    m.update(contrast_macros("secondarySemanticSocialVsMixed", est.row("secondary/semantic_change", term="social_gt_mixed")))

    ordering = est.table("secondary/phase2_accuracy")
    prefixes = {
        "sep_gt_mixed": "secondaryAccSepVsMixed",
        "mixed_gt_social": "secondaryAccMixedVsSocial",
        "social_gt_socialfirst": "secondaryAccSocialVsSocialFirst",
    }
    if not ordering.empty:
        for r in each_row(ordering, "analysis", "term"):
            if r["analysis"] == "phase2_accuracy_ordering" and r["term"] in prefixes:
                m.update(contrast_macros(prefixes[r["term"]], r))
    # The block slope averaged over the four conditions (log odds per block)
    block = pick_row(ordering, analysis="phase2_accuracy_block")
    m.update(coef_macros("secondaryAccBlock", block))
    m.update(interval_macros("secondaryAccBlock", block))

    adv = est.row("secondary/ingroup_advantage", analysis="ingroup_advantage")
    if adv is not None:
        m.update(from_row(adv, {
            "secondaryIngroupListeners": fmt_count(adv["n_obs"]),
            "secondaryIngroupGames": fmt_count(adv["n_games"]),
        }))
    m.update(coef_macros("secondaryIngroupAdv", adv))
    m.update(contrast_macros("secondaryIngroupAmplify", est.row("secondary/ingroup_advantage", analysis="ingroup_advantage_amplification")))
    m.update(coef_macros("secondaryIngroupAdvMinFive", est.row("secondary/ingroup_advantage", analysis="ingroup_advantage_min_five")))

    sa = est.row("secondary/specificity_vs_social_accuracy", analysis="specificity_vs_social_accuracy")
    if sa is not None:
        m.update(from_row(sa, {
            "secondaryGsSocialEst": fmt_stat(sa["estimate"]),
            "secondaryGsSocialLo": fmt_stat(sa["lower"]),
            "secondaryGsSocialHi": fmt_stat(sa["upper"]),
            "secondaryGsSocialP": fmt_pval(sa["p_value"]),
            "secondaryGsSocialNGames": count(sa["n_games"]),
        }))
    sa_wls = est.row("secondary/specificity_vs_social_accuracy", analysis="specificity_vs_social_accuracy_wls")
    if sa_wls is not None:
        m.update(from_row(sa_wls, {
            "secondaryGsSocialWlsEst": fmt_stat(sa_wls["estimate"]),
            "secondaryGsSocialWlsLo": fmt_stat(sa_wls["lower"]),
            "secondaryGsSocialWlsHi": fmt_stat(sa_wls["upper"]),
            "secondaryGsSocialWlsP": fmt_pval(sa_wls["p_value"]),
        }))

    trend = est.row("secondary/social_accuracy_trend", analysis="social_accuracy_trend")
    m.update(coef_macros("secondarySocialAccBlock", trend))
    if trend is not None:
        m.update(from_row(trend, {
            "secondarySocialAccMean": fmt_stat(trend["outcome_mean"]),
            "secondarySocialAccN": fmt_count(trend["n_scored"]),
        }))

    # The block slope averaged over the four conditions (log words per block)
    length_block = est.row("secondary/phase2_length", analysis="phase2_length_block")
    m.update(coef_macros("secondaryLengthBlock", length_block))
    m.update(interval_macros("secondaryLengthBlock", length_block))

    # The share of speaker-tangram observations whose Phase 2 description
    # moved away from the Phase 1 one, by condition
    switched = est.table("secondary/semantic_change_switched")
    if not switched.empty:
        for r in each_row(switched, "condition"):
            m.update(from_row(r, {f"secondarySwitched{condition_macro_name(r['condition'])}": fmt_stat(r["prop_switched"])}))
    return m


FAMILIES = {"checks": checks_macros, "primary": primary_macros, "secondary": secondary_macros}


def main():
    parser = argparse.ArgumentParser(description="Write the inferential macros of one dataset from its estimates tables")
    add_dataset_argument(parser)
    add_allow_removed_argument(parser)
    args = parser.parse_args()
    dirs = dataset_dirs(args.dataset)
    if not dirs.estimates.is_dir():
        raise SystemExit(f"Error: no estimates for dataset '{dirs.name}' at {dirs.estimates}; run `make estimates` first")
    if dirs.name != "full":
        print(f"Dataset '{dirs.name}' is not the full sample: the macros written to {dirs.macros} are not results.")
    est = Estimates(dirs.estimates)
    files = {stats_file(family, dirs): build(est) for family, build in FAMILIES.items()}
    write_stats_files(files, source=SOURCE, dataset=dirs.name, allow_removed=args.allow_removed)
    duplicates = check_unique_names(dirs.macros)
    if duplicates:
        raise SystemExit(f"Error: macro names defined in more than one stats file: {duplicates}")


if __name__ == "__main__":
    main()
