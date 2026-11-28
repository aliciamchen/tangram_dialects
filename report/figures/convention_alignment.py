"""Where Phase 2 descriptions stand relative to what the groups said at the
end of Phase 1, five panels from two measures. For the first two panels a
group's convention for a tangram is the mean embedding of its members' final
Phase 1 descriptions of it, and every Phase 2 description is scored by its
cosine similarity to its own group's convention and to each other group's.

similarity: the similarity to the speaker's own group's convention (solid)
and to the other groups' conventions (the mean over them, dashed), block by
block through Phase 2 with the four conditions overlaid, each game a thin
line behind its condition's mean and bootstrap interval. A falling solid line is drift away from
the group's own convention; the dashed line falling is further divergence
from the other groups, rising is adoption of their descriptions.

borrowed: the share of descriptions closer to another group's convention
than to the speaker's own, by block, drawn the same way. In refer_separated, whose groups never
meet, the share is the floor the measure has when nothing is borrowed.

The three outcome panels score a Phase 2 description by its group specificity,
the game-level contrast applied to one description: its mean cosine
similarity to its speaker's groupmates' end-of-Phase-1 descriptions of the
tangram minus its mean similarity to the other groups' members'. The
end-of-Phase-1 descriptions are each player's last description of the tangram
in the final window of Phase 1, the descriptions the Phase 1 group-specificity
endpoint is fit to, and the speaker's own is left out, since that endpoint
pairs different speakers only. The score is therefore on the endpoint's
scale: its mean over a game's end-of-Phase-1 descriptions tracks the game's
coefficient.

outcomes: in the two social conditions pooled, how well a description was
understood as a function of its group specificity, the descriptions cut
into thirds by it, low, middle and high: the share of in-group listeners who
selected the target (solid) and of out-group listeners who did (dashed, the
in-group/out-group convention), each a point with its bootstrap interval
over games, the two series dodged by points within a third. In-group
comprehension rises with specificity while out-group comprehension falls:
the tradeoff a group-specific description makes, as one scissors shape.

outcomes_refer_mixed: the same for refer_mixed, the one mixed condition
without the social task. Its descriptions are cut at the social
descriptions' thirds, so that low, middle and high mean the same specificity
in every outcome panel.

outcomes_recognition: over the same thirds in the two social conditions, the
share of group judgments made in time that answer "same group"
(group_judgments()), by listeners from the speaker's group (solid, circles:
the hit rate) and by listeners from another group (dashed, triangles: the
false-alarm rate), with chance at one half. The more group-specific a
description, the more often its own group takes its speaker for one of
theirs and the less often another group does. It shares its y axis with the
other panels of group judgments (group_recognition.py,
recognition_by_similarity.py).

A game's per-block value rests on at most eighteen descriptions, so its line
is noisy; the y ranges hold every game's line. Both measures are descriptive;
the preregistration names neither. They are computed here from the embeddings
the measures step wrote (data/<dataset>/measures/embeddings.npy, one row per
utterance of the table the models read). The first two panels leave out a
description whose own group left no final Phase 1 description of the tangram
or that has no other group's convention to compare with; the outcome panels
leave out one with no groupmate's or no other group's end-of-Phase-1
description of the tangram. The panels are placed by hand in
the article in the square plotting area of the Phase 2 panels, carry no
letter or title, and leave the game counts to the caption. The two
comprehension panels name their listeners beside the line ends; the
recognition panel, like the other panels of group judgments, names nothing."""

from __future__ import annotations

import numpy as np
import pandas as pd

from report.bootstrap import bootstrap_mean
from report.figures._common import (
    GUESS_CHANCE,
    SAME_GROUP_LABEL,
    SOCIAL_CONDITIONS,
    SPEAKER_LINESTYLES,
    SPEAKER_MARKERS,
    SPEAKERS,
    dodge,
    draw_trajectory,
    group_judgments,
    is_true,
    label_lines,
    listener_trials,
    panel_figure,
    phase1_conventions,
    reference_line,
    trajectory_table,
    utterance_embeddings,
)
from report.plot_style import (
    BETWEEN_LINESTYLE,
    CONDITION_ORDER,
    GROUP_ORDER,
    INK,
    INTERVAL_LINE,
    MARKER_AREA,
    MEAN_LINE,
    PHASE2_RANGE,
    PHASE2_TICKS,
    PHASE_POINT,
    SQUARE_PANEL_AXES,
)

ANCHORS = ["own", "other"]
ANCHOR_LINESTYLES = {"own": "-", "other": BETWEEN_LINESTYLE}
# An outcome panel's two series are SPEAKERS, a listener and a speaker from the same original group
# or from different ones, which the comprehension panels name from the description's side
LISTENER_WORDS = {"in_group": "in-group\nlistener", "out_group": "out-group\nlistener"}
LISTENER_COLORS = {speaker: INK for speaker in SPEAKERS}
LISTENER_DODGE = {"in_group": -1.6, "out_group": 1.6}  # points, the two series side by side within a third
NAME_GAP = 5.6  # points from a mark's center to its listener's name, clear of the mark
CIRCLES = {speaker: "o" for speaker in SPEAKERS}  # the comprehension panels' marks, their lines being named
THIRDS = ["low", "middle", "high"]
MARGINS = dict(left=0.62, right=0.12, top=0.12, bottom=0.42)  # the y label, nothing, nothing, the x axis
OUTCOME_MARGINS = dict(left=0.62, right=1.05, top=0.12, bottom=0.42)  # the listeners' two-line names beside the line ends
KEYS = ["gameId", "speakerId", "target", "gameBlock", "condition"]


def _alignment(utterances: pd.DataFrame, embeddings: np.ndarray) -> pd.DataFrame:
    """One row per Phase 2 description: its similarity to its own group's convention and to the other groups'."""
    conventions = phase1_conventions(utterances, embeddings)
    rows = []
    for (game, target), part in utterances[utterances["phaseNum"] == 2].groupby(["gameId", "target"]):
        groups = [g for g in GROUP_ORDER if (game, g, target) in conventions]
        if len(groups) < 2:
            continue
        sims = embeddings[part["row"].to_numpy()] @ np.stack([conventions[(game, g, target)] for g in groups]).T
        for sim, utterance in zip(sims, part.itertuples()):
            if utterance.originalGroup not in groups:
                continue
            own = groups.index(utterance.originalGroup)
            others = np.delete(sim, own)
            rows.append({
                "gameId": game, "speakerId": utterance.playerId, "target": target, "gameBlock": utterance.gameBlock,
                "condition": utterance.condition, "own": sim[own], "other": others.mean(),
                "borrowed": float(others.max() > sim[own]),
            })
    return pd.DataFrame(rows)


def _specificity(utterances: pd.DataFrame, embeddings: np.ndarray) -> pd.DataFrame:
    """One row per Phase 2 description: its group specificity, the mean similarity to its speaker's
    groupmates' end-of-Phase-1 descriptions of the tangram minus the mean similarity to the other
    groups' members'."""
    rows = []
    for (game, target), part in utterances.groupby(["gameId", "target"]):
        window = part[(part["phaseNum"] == 1) & is_true(part["finalWindow"])]
        reference = window.sort_values("blockNum").groupby("playerId").tail(1)
        players, groups = reference["playerId"].to_numpy(), reference["originalGroup"].to_numpy()
        described = part[part["phaseNum"] == 2]
        sims = embeddings[described["row"].to_numpy()] @ embeddings[reference["row"].to_numpy()].T
        for sim, utterance in zip(sims, described.itertuples()):
            groupmates = (groups == utterance.originalGroup) & (players != utterance.playerId)
            other_groups = groups != utterance.originalGroup
            if not groupmates.any() or not other_groups.any():
                continue
            rows.append({
                "gameId": game, "speakerId": utterance.playerId, "target": target, "gameBlock": utterance.gameBlock,
                "condition": utterance.condition, "specificity": sim[groupmates].mean() - sim[other_groups].mean(),
            })
    return pd.DataFrame(rows)


def _outcomes(dirs, specificity: pd.DataFrame) -> pd.DataFrame:
    """Each outcome's share by third of group specificity and by listener (`speaker`, in SPEAKERS),
    with its bootstrap interval over games: the target selected, for the social conditions pooled
    (panel `outcomes`) and for refer_mixed (`outcomes_refer_mixed`), and "same group" answered, for
    the social conditions (`outcomes_recognition`); `x` is the third's position, 0 to 2. The thirds
    are cut on the social descriptions and the outer edges left open, so every refer_mixed
    description falls in one."""
    trials = listener_trials(dirs, phase=2)
    trials["speaker"] = np.where(is_true(trials["inGroupSpeaker"]), "in_group", "out_group")
    social = specificity[specificity["condition"].isin(SOCIAL_CONDITIONS)]
    edges = social["specificity"].quantile(np.linspace(0, 1, len(THIRDS) + 1)).to_numpy().copy()
    edges[0], edges[-1] = -np.inf, np.inf
    binned = specificity.assign(bin=pd.cut(specificity["specificity"], edges, labels=False))
    panels = {  # the listener rows of each panel and the outcome whose share it shows
        "outcomes": (trials[trials["condition"].isin(SOCIAL_CONDITIONS)], "correct"),
        "outcomes_refer_mixed": (trials[trials["condition"] == "refer_mixed"], "correct"),
        "outcomes_recognition": (group_judgments(dirs), "same"),
    }
    rows = []
    for panel, (part, outcome) in panels.items():
        joined = part.merge(binned[KEYS + ["bin"]], on=KEYS)
        for (speaker, b), cell in joined.groupby(["speaker", "bin"]):
            est = bootstrap_mean(cell, outcome)
            rows.append({"panel": panel, "speaker": speaker, "bin": int(b), "x": int(b), "value": est.mean,
                         "lower": est.lower, "upper": est.upper, "n_games": est.n_games, "n_obs": est.n_obs,
                         "level": "condition"})
    return pd.DataFrame(rows)


def data(dirs) -> pd.DataFrame:
    utterances, embeddings = utterance_embeddings(dirs)
    alignment = _alignment(utterances, embeddings)
    return pd.concat(
        [
            *(trajectory_table(alignment, anchor, "similarity").assign(anchor=anchor) for anchor in ANCHORS),
            trajectory_table(alignment, "borrowed", "borrowed"),
            _outcomes(dirs, _specificity(utterances, embeddings)),
        ],
        ignore_index=True,
    )


def plot(df: pd.DataFrame) -> dict:
    return {
        "similarity": _similarity(df[df["panel"] == "similarity"]),
        "borrowed": _borrowed(df[df["panel"] == "borrowed"]),
        "outcomes": _comprehension(df[df["panel"] == "outcomes"]),
        "outcomes_refer_mixed": _comprehension(df[df["panel"] == "outcomes_refer_mixed"]),
        "outcomes_recognition": _recognition(df[df["panel"] == "outcomes_recognition"]),
    }


def _similarity(table: pd.DataFrame):
    """Own convention solid and the other groups' dashed, the condition in the color."""
    fig, ax = panel_figure(axes=SQUARE_PANEL_AXES, **MARGINS)
    for anchor in ANCHORS:
        draw_trajectory(ax, table[table["anchor"] == anchor], CONDITION_ORDER, blocks=PHASE2_RANGE,
                        linestyle=ANCHOR_LINESTYLES[anchor])
    ax.set_xticks(PHASE2_TICKS)
    ax.set_ylim(0.2, 1.0)
    ax.set_ylabel("Similarity to the\nPhase 1 conventions")
    return fig


def _borrowed(table: pd.DataFrame):
    fig, ax = panel_figure(axes=SQUARE_PANEL_AXES, **MARGINS)
    draw_trajectory(ax, table, CONDITION_ORDER, blocks=PHASE2_RANGE)
    ax.set_xticks(PHASE2_TICKS)
    ax.set_ylim(0, 0.5)
    ax.set_ylabel("Share of descriptions\ncloser to another\ngroup's convention")
    return fig


def _draw_thirds(ax, table: pd.DataFrame, markers: dict) -> None:
    """The two listeners' shares over the thirds of group specificity, each a point with its interval,
    in-group solid and out-group dashed, dodged by points within a third."""
    for speaker in SPEAKERS:
        s = table[table["speaker"] == speaker].sort_values("x")
        shift = dodge(ax, LISTENER_DODGE[speaker])
        marker = markers[speaker]
        ax.plot(s["x"], s["value"], color=INK, linestyle=SPEAKER_LINESTYLES[speaker], zorder=2, transform=shift, **MEAN_LINE)
        ax.vlines(s["x"], s["lower"], s["upper"], color=INK, zorder=3, transform=shift, **INTERVAL_LINE)
        ax.scatter(s["x"], s["value"], color=INK, marker=marker, zorder=4, transform=shift,
                   **{**PHASE_POINT, "s": PHASE_POINT["s"] * MARKER_AREA[marker]})
    ax.set_xlim(-0.4, len(THIRDS) - 0.6)
    ax.set_xticks(range(len(THIRDS)))
    ax.set_xticklabels(THIRDS)
    ax.set_xlabel("Group specificity of description")


def _comprehension(table: pd.DataFrame):
    """The share of listeners who selected the target, each listener named beside its line's right
    end: these are the panels that name their lines."""
    fig, ax = panel_figure(axes=SQUARE_PANEL_AXES, **OUTCOME_MARGINS)
    _draw_thirds(ax, table, CIRCLES)
    ax.set_ylim(0.4, 1.0)
    ax.set_yticks([0.4, 0.6, 0.8, 1.0])
    label_lines(ax, table, "speaker", SPEAKERS, LISTENER_WORDS, LISTENER_COLORS, x="x", y="value",
                shifts=LISTENER_DODGE, gap=NAME_GAP)
    ax.set_ylabel("Referential accuracy")
    return fig


def _recognition(table: pd.DataFrame):
    """The share answering "same group", hits with circles and false alarms with triangles, on the
    axis of the other panels of group judgments and, like them, with no names."""
    fig, ax = panel_figure(axes=SQUARE_PANEL_AXES, **MARGINS)
    _draw_thirds(ax, table, SPEAKER_MARKERS)
    reference_line(ax, GUESS_CHANCE, "chance")
    ax.set_ylim(0, 1)
    ax.set_yticks([0, 0.5, 1])
    ax.set_ylabel(SAME_GROUP_LABEL)
    return fig
