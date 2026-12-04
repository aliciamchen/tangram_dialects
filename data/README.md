# Dataset codebook

Each dataset is stored in `data/<name>/`. The `tables/` directory contains the processed data, `measures/` contains similarities and description properties, and `model_inputs/` contains the aggregated tables used by the analyses. The table below describes the remaining files.

| Path | Written by | Contents |
|---|---|---|
| `data/<name>/` | by hand | `runs.txt`, the Empirica export timestamps the dataset is built from, and the exclusion and exception files described below |
| `data/<name>/raw/` | `make data` | The raw Empirica tables, stacked across those exports, with identifying columns removed, and the `manifest.json` that records what went into them |
| `data/<name>/tables/` | `make data` | The analysis-ready tables described in this file: `games`, `players`, `exit_survey`, `trials`, `messages`, `speaker_utterances`, `speaker_utterances_filtered`, `social_guesses` and `dropouts` |
| `data/<name>/classifier/` | `make data` | The message filter's label cache, the record of the model that wrote it, and the author's annotation check |
| `data/<name>/measures/` | `make data` | The measures computed from the descriptions: the SBERT embeddings, the pairwise and block-by-block similarity tables in sentence-embedding and content-word (Jaccard) versions, each speaker's Phase 1 to Phase 2 similarity, and the per-description properties |
| `data/<name>/model_inputs/` | `make data` | The aggregated tables the models are fit to |
| `data/<name>/cache/` | `make estimates` | Fitted objects kept between runs: the permutation results, the brms fits and the H4 models that later scripts reuse; never committed |
| `results/estimates/` | `make estimates` | One tidy estimates table per analysis script, with a `manifest.json` naming the script, the columns and the git commit that wrote each |
| `results/macros/` | `make report` | The six macro files the manuscript reads, and `index.csv`, which says for each macro where its value comes from |
| `results/plots/` | `make report` | The figure panels as PDFs, and `index.csv`, which identifies the code and data behind each panel |

The study dataset is `data/full/` and is not included in the repository. Other datasets write their results to `data/<name>/results/`.

## Using a dataset

To reproduce the analyses and reports, keep the dataset's `tables/`, `classifier/` and `measures/` directories together, including `speaker_utterances_filtered.source.json` in `tables/`. Also include `participant_exclusions.csv`, `technical_exclusions.csv` when present, and `raw/manifest.json`: the report reads these files to count exclusions. `make model-inputs estimates report` rebuilds the model inputs and results from these files.

The full integrity suite (`make test`) additionally needs the anonymized CSVs in `raw/`, `runs.txt`, and any `exclude_games.txt` and `integrity_exceptions.csv` supplied with the dataset. These checks compare the processed data with the raw records and documented exceptions. The Python unit tests (`make test-unit`) need no dataset.

For an interactive analysis, load the tables from the repository root:

```python
import pandas as pd
from preprocessing.dataset_paths import dataset_dirs

dirs = dataset_dirs("full")
trials = pd.read_csv(dirs.tables / "trials.csv", low_memory=False)
```

```r
source("stats/config.R")
tables <- load_tables("games", "trials")
```

Timestamps come from two clocks. Browser timestamps (`selectionRenderedAt`, `tangramSelectedAt`, `clickedAt`, `socialGuessSelectedAt`, `composeStartedAt` and message `timestamp`) should only be subtracted within a participant, because participants' clocks can differ. The derived durations (`selectionRt`, `socialGuessRt`, `composeMs`) use within-participant differences. Server timestamps (`selectionStartedAt`, `selectionEndedAt`, `gameStartTime`, `gameEndTime`) can be compared across participants.

## Processing exports

After completing the [Python setup](../README.md#analysis-setup), put each export at `experiment/data/<timestamp>/empirica-export-<timestamp>.zip`. Create `data/<name>/runs.txt` with one export timestamp per line, and add any exclusion files described below. From the repository root, run `make data DATASET=<name>`, replacing `<name>` with your dataset name.

The message classifier needs [Google Cloud application-default credentials](https://docs.cloud.google.com/docs/authentication/set-up-adc-local-dev-environment) and a project with Vertex AI enabled. Set `GOOGLE_CLOUD_PROJECT` to that project, or select it in your gcloud configuration. The classifier reports the estimated number of calls and asks before spending credit; existing labels are reused. Computing the measures also downloads a sentence-transformer model when it is not already cached.

For a local check without classification, run `make extract combine process-no-filter DATASET=<name>`. Without a current filtered utterance file, this uses all speaker messages, so its results will differ from an analysis with non-referential messages removed.

## Provenance and input files

| File | Written by | Contents |
|------|-----------|----------|
| `runs.txt` | `extract_run.py`, or by hand | The Empirica export timestamps combined into the dataset, one per line, with `#` comments. Exports are cumulative snapshots of one server, so listing several from the same server is safe: `combine_runs.py` keeps the newest version of each record |
| `raw/manifest.json` | `combine_runs.py` | The provenance of `raw/`: the source runs, per-table row counts, the lobby-timeout games that were filtered out (`filtered_failed_games`), the games dropped through `exclude_games.txt` (`excluded_games`), the number of dropout records, and the records seen in more than one export |
| `exclude_games.txt` | by hand, optional | Game ids that ran on the production server but are not data: rehearsals, deploy checks, and games with a participant who had already played a full game in an earlier session. One id per line, with its reason as a `#` comment. `combine_runs.py` drops them with every dependent row and records the ids in the manifest |
| `participant_exclusions.csv` | by hand, optional | `playerId,reason`, both required. `preprocessing.py` drops the player's messages from `messages.csv` and both utterance files, so every measure excludes them; flags `excluded` and `exclusionReason` on their rows and on the rows of the listeners they spoke to in `trials.csv` and `social_guesses.csv`; and blanks their `exitSurvey_*` answers in `players.csv` (the answers stay in `raw/`). `responseOpportunity` is left as computed |
| `technical_exclusions.csv` | by hand, optional | `gameId,playerId,roundId,outcome,reason`: listener failures documented as technical. `outcome` is `referential`, `social` or `both` and a reason is required; `preprocessing.py` empties the affected `correct`, so the observation is missing rather than unsuccessful |
| `tables/dropouts.csv` | `combine_runs.py` | One row per player record that never played a real game: quiz failures (`exitReason` = `quiz failed`, with the number of attempts), lobby timeouts (`ended` = `game failed`) and arrivals after the games were full (`ended` = `no more games`). `batchId` is the batch the record was attached to; `condition` and `tangramSet` come from that batch's treatment when the batch had exactly one, and are empty when the batch listed several or the participant never reached one. These records are removed from `raw/player.csv`, so this file is what the attrition report counts |
| `integrity_exceptions.csv` | by hand, optional | `invariant,gameId,playerId,roundId,reason`: documented data loss or recording errors checked by `preprocessing/test_data_integrity.py`. `roundId` is empty for a player-level case. The tests fail if an exception is undocumented or if a documented exception no longer occurs |
| `classifier/messages_classified.csv` | `filter_nonreferential.py classify` | `messages.csv` plus the classifier's verdict on each speaker message: `llm_label` (`R` or `NR`) and `is_referential`; listener messages are `True` with no label. It is also the label cache, keyed on game, round, sender, timestamp and text, so `classify` sends only the speaker messages that have no label here |
| `tables/speaker_utterances_filtered.source.json` | `filter_nonreferential.py apply` | The SHA-256 hash and row count of the `messages.csv` used to build the filtered utterances. Keep this file with the CSVs: the analyses refuse filtered utterances if it is missing or does not match. Reprocessing messages deletes a filtered file that no longer matches |

## games.csv

One row per game.

| Column | Description |
|--------|-------------|
| `gameId` | Game identifier |
| `condition` | `refer_separated`, `refer_mixed`, `social_mixed` or `social_first` |
| `tangramSet` | Which of the two tangram image sets was used |
| `numPlayers` | Number of players in the game |
| `activeGroups` | Number of original groups still viable when the game ended (0 if every group was disbanded) |
| `activeGroupsMin` | The fewest groups any Phase 2 trial was played with: per Phase 2 round, the server's `reshuffle_groups` count where the export has it (September 2026 onward), otherwise the number of groups with a speaker in that round, minimized over rounds. It is below `activeGroups` in the mixed conditions when a reduced roster formed fewer groups than there were viable original groups |
| `phase1Blocks`, `phase2Blocks` | Number of blocks in each phase |
| `ranToCompletion` | Whether at least two original groups were still viable when the game ended (`activeGroups`); these games enter the primary analyses |
| `completeNine` | Whether the game ran to completion with all nine players still active, the restriction the intact-games analyses and figures use |
| `ended` | Whether Empirica marked the game as ended |
| `endedReason` | `end of game` when the game ran to completion, `all players removed` when it ended early |
| `gameTerminated` | Whether the researcher stopped the game from the admin panel |
| `batchId` | The Empirica batch the game was started from |
| `sourceRun` | The export timestamp (an entry of `runs.txt`) the game's records were read from: the newest export that contained it |

## players.csv

One row per player.

| Column | Description |
|--------|-------------|
| `playerId` | Player identifier |
| `gameId` | The player's game |
| `name` | Display name at the end of the game |
| `originalName` | Display name assigned at the start |
| `originalGroup` | Group assigned at game start (A, B or C) |
| `playerIndex` | Speaker-rotation index within the original group (0, 1 or 2). The designated speaker of block b is the member with index b mod 3, and the Phase 2 reshuffle places one player of each index in every group |
| `score` | Total points earned |
| `bonus` | Monetary bonus (score times the bonus rate) |
| `isActive` | Whether the player stayed in the game to the end |
| `idleRounds` | Number of rounds the player was idle |
| `exitReason` | Why a player left early: `player timeout` (idle for three rounds), `low accuracy` (failed the Phase 1 accuracy check), `group disbanded`, `insufficient groups`, `insufficient groups after accuracy check` or `game terminated`; empty for players who finished |
| `removed` | Whether the player was taken out of the game before its end (`isActive` is false) |
| `removalReason` | The category of a removed player's `exitReason`: `idle`, `low accuracy`, `group disbanded`, `insufficient groups`, `game terminated`, or `other` for a reason outside these; empty for players who finished |
| `removedNoFault` | Whether the removal was through no fault of the participant: their group fell apart, too few groups remained for the game to go on, or the batch was stopped. These players are compensated for their time and reported apart from players removed for inactivity or their group's low accuracy |
| `ended` | Empirica's end status, `game ended` for everyone once the game has ended, removed players included; `exitReason` carries the information about removal |
| `gameStartTime`, `gameEndTime` | When the player started and ended, in ms since the epoch on the server's clock; the difference gives the time-prorated base pay |
| `minutesSpent` | Whole minutes between start and end |
| `quizAttempts` | How many attempts the player took to pass the comprehension quiz, out of three |
| `shuffledTangrams` | The order the 16 tangrams appeared in on this player's own grid, as a JSON list. Every player sees a different order, which is what makes position-based descriptions fail |
| `partialPay`, `partialBasePay`, `partialBonus` | Compensation of a removed player: the total, the time-prorated base pay and the bonus (zero for idle removals); empty for players who finished |
| `phase1LengthChange` | Mean word count of the player's descriptions in their last Phase 1 block as speaker minus that in their first, from the unfiltered utterances; empty if they spoke in fewer than two Phase 1 blocks, and for an excluded participant, whose messages are removed before it is computed |
| `lengthIncreaseFlag` | Whether `phase1LengthChange` exceeds 5 words. Lengthening descriptions are the signature of the simulated LLM agents, so flagged players' chat logs are inspected for AI use; the flag triggers an inspection, not an exclusion |
| `exitSurvey_understood` | Understood the instructions (`yes`/`no`) |
| `exitSurvey_groupIdentification` | "How much did you feel a sense of being a part of your Phase 1 group?" (1 to 7) |
| `exitSurvey_groupCloseness` | "How close did you feel to the people in your Phase 1 group?" (1 to 7) |
| `exitSurvey_groupLanguage` | Noticed the group developing its own way of describing the pictures (`yes`/`no`) |
| `exitSurvey_strategy` | Free text: their strategy in the game |
| `exitSurvey_feltHuman` | Felt they were playing with other humans (`yes`/`no`); games with any `no` are inspected |
| `exitSurvey_age` | Self-reported age |
| `exitSurvey_gender` | `male`, `female`, `non-binary`, `other` or `prefer-not-to-say` |
| `exitSurvey_education` | Education level, one of RefBank's five categories: `less-than-high-school`, `high-school`, `some-college`, `bachelors` or `advanced-degree` |
| `exitSurvey_nativeLanguage`, `exitSurvey_race` | First language and race or ethnicity, free text, optional; collected because RefBank records them |
| `exitSurvey_fair` | Free text: whether the pay was fair. Optional, so empty when left blank |
| `exitSurvey_feedback` | Free text: additional comments |
| `clientViewportWidth`, `clientViewportHeight` | Size of the browser viewport at the start of the session, in CSS pixels. The task is a 4 by 4 grid of tangrams, so this bears on visual search |
| `clientScreenWidth`, `clientScreenHeight`, `clientDevicePixelRatio`, `clientTouch` | Screen size, pixel density and whether the device reports touch input |
| `clientTimezoneOffsetMin`, `clientLanguage` | Timezone offset from UTC in minutes and the browser's language |
| `tabHiddenCount`, `tabHiddenMs` | How many times the participant switched away from the tab and the total time it was hidden. A trailing switch with no return counts but adds no time |
| `offlineCount`, `resizeCount` | How many times the browser lost its network connection and came back, and how many times the window was resized. An outage is recorded once the connection returns, so a participant who never came back contributes no count |
| `engagementLogTruncated` | Whether the engagement log hit its 200-event cap |
| `disconnectCount`, `disconnectMs` | How many times the connection to the game server (the websocket, not the network) dropped during the game, and the total time it was down. Only the part of a drop between the player's `gameStartTime` and `gameEndTime` counts, so a drop in the lobby or on the final page adds nothing; the window is moved onto the participant's clock with the offset estimated from their own trials, the median of `selectionRenderedAt` minus `selectionStartedAt`. The browser raises no event when only the websocket drops, which is the common case on a busy server, so these are the record of the drops participants reported. Sessions from 2026-09-25 only |
| `pageLoadCount`, `reloadCount` | How many times the game page was loaded, and how many of those loads were reloads. Sessions from 2026-09-25 only |
| `connectionLogTruncated` | Whether the connection log hit its event cap. Sessions from 2026-09-25 only |
| `excluded`, `exclusionReason` | Whether the player is listed in `participant_exclusions.csv`, and why. Their survey answers above are blank when so |

The raw user agent, which the client records so a live problem can be debugged against the real browser, is a fingerprinting vector and is stripped at anonymization. The per-event engagement and connection logs stay in `raw/player.csv`; the columns here are their summaries. Players removed at the Phase 1 accuracy check complete both survey pages too.

## exit_survey.csv

One row per player who answered at least one exit-survey item, in the order of `players.csv`. This table is used by the survey analyses and contains numeric versions of the rating and age fields. Excluded participants have no row because their survey answers are blank in `players.csv`.

| Column | Description |
|--------|-------------|
| `gameId`, `playerId`, `originalGroup` | The game, the respondent and their initial group |
| `condition` | The game's condition |
| `respondent` | `completed` for a player who finished the game, `removed` for one the game removed |
| `groupIdentification`, `groupCloseness`, `age` | The `exitSurvey_` items of those names in `players.csv`, as numbers; an answer that is not a number is empty |
| `gender`, `education`, `understood`, `groupLanguage`, `feltHuman` | The closed questions, in lower case |
| `strategy`, `fair`, `feedback`, `nativeLanguage`, `race` | The remaining items, as answered |

## trials.csv

One row per player per reference-game round. Grouping rows by `gameId`, `roundId` and `currentGroup` recovers every group as it was played, and `speakerId` and `inGroupSpeaker` make each listener's speaker explicit, so the interaction history of a game can be reconstructed from this table alone.

| Column | Description |
|--------|-------------|
| `gameId`, `playerId`, `playerName` | The game, the player and the player's display name on this trial |
| `originalGroup` | The player's initial group (A, B or C) |
| `currentGroup` | The player's group on this trial; it changes every Phase 2 trial in the mixed conditions |
| `role` | `speaker` or `listener` |
| `blockNum` | Block number within the phase, from 0 |
| `phase` | Always `refgame`; the transition screens have no rows |
| `phaseNum` | 1 or 2 |
| `target` | The target tangram, for example `page5-28` |
| `trialNum` | Sequential trial number within the game |
| `tangramSet` | Which tangram set was used |
| `repNum` | How many times this speaker has described this target within the phase, counting this trial. Speaker rows only |
| `clicked` | Which tangram the listener clicked; empty for speakers and timeouts |
| `clickedCorrect` | Whether the listener's click was correct; empty for speakers |
| `roundScore` | Points awarded on this trial |
| `timeout` | Whether the listener had no scored selection at the deadline, through no click or a late one |
| `lateClick`, `lateSocialGuess` | Whether the listener's selection, or their social guess, reached the server after the Selection deadline: unscored, but not counted as idle |
| `hasSpeakerMessage`, `responseOpportunity` | Whether this trial's speaker sent a message, and whether the row is an eligible listener response opportunity (a listener whose speaker sent a message), which is the accuracy denominator |
| `clickedAt` | When the listener's selection was committed to the server, on the participant's clock. In the social conditions this is the submit time, so use `tangramSelectedAt` for a response time |
| `tangramSelectedAt` | When the listener chose a tangram, on the participant's clock: the same moment as `clickedAt` in the referential conditions, earlier in the social conditions, where both answers are held until submit. The only selection time comparable across conditions |
| `selectionRenderedAt` | When the Selection stage first appeared on this participant's screen, on their clock |
| `selectionRt` | `tangramSelectedAt` minus `selectionRenderedAt`, the listener's response time in ms |
| `socialGuessSelectedAt`, `socialGuessRt` | The same pair for the social-identification answer. Social conditions only |
| `selectionStartedAt`, `selectionEndedAt` | When the Selection stage started and ended on the server's clock, so comparable across everyone |
| `selectionDurationMs` | How long the Selection stage ran, in ms; shorter than the configured duration when every player responded early. Empty where the recorded endpoints are unusable, because they come from Empirica's last-changed timestamps, which a rewrite can put out of order |
| `speakerId` | The speaker of this player's group on this trial; equals `playerId` on speaker rows |
| `inGroupSpeaker` | For listeners, whether the speaker came from the listener's original group; empty on speaker rows |
| `groupSize` | Number of players in this player's group on this trial: 3, or 2 after a dropout |
| `speakerReassigned` | Whether the group's speaker was not the block's designated one (the member with rotation index `blockNum` mod 3), which happens after a removal. Recorded by the server, and derived from `playerIndex` for an export that predates that record |
| `reshuffleMode` | In Phase 2 of the mixed conditions, the server's record of the trial's reshuffle: `constrained` when every group was a trio with exactly one in-group listener, `reduced` otherwise. Empty in Phase 1 and in `refer_separated` |
| `serverSpeakerId`, `serverInGroupListener`, `serverGroupSize` | The server's own record of the speaker, the listener's in-group status and the group size, written at role assignment from September 2026. The three columns above them are derived from the trio membership in this table, and the integrity suite checks that the two agree |
| `reshuffleGroups`, `reshuffleTrios`, `reshuffleTriosOk`, `reshufflePairs` | The reshuffle's tally for a mixed Phase 2 trial: how many groups it formed, how many were trios, how many trios had exactly one in-group listener, and how many were pairs. The same for every player in the round; empty in Phase 1 and in `refer_separated` |
| `excluded`, `exclusionReason` | Whether the row is excluded through `participant_exclusions.csv` and why: the participant's own reason on their rows, `speaker excluded: <reason>` on the rows of listeners they described to |
| `condition` | The game's condition, as in `games.csv` |
| `block` | The block within the phase counted from 1, the paper's numbering (`blockNum` + 1) |
| `gameBlock` | The block counted across the game with this game's own Phase 1 length, so Phase 2 of a 6 + 6 game starts at 7 |
| `correct` | The referential accuracy outcome under the preregistered response-opportunity rule: 1 for a correct selection that reached the server by its scoring cutoff, 0 for an incorrect one, a timeout or a late arrival. Empty where the row is not a response opportunity, and where a participant exclusion or a documented technical failure (`technical_exclusions.csv`) made the observation missing |
| `onTime` | Whether a scored selection reached the server by the cutoff; empty where the row is not a response opportunity |

## messages.csv

One row per chat message. The server copies each message onto every group member's round, and the copies are collapsed here.

| Column | Description |
|--------|-------------|
| `gameId`, `roundId`, `trialNum`, `blockNum`, `phase`, `phaseNum`, `target`, `tangramSet` | The round the message was sent in, as in `trials.csv` |
| `group` | The sender's group on that trial |
| `senderId`, `senderName`, `senderRole` | The sender, their display name at the time (masked in mixed Phase 2) and their role, `speaker` or `listener` |
| `text` | The message |
| `timestamp` | When the message was sent, on the sender's clock |
| `composeStartedAt` | When the sender typed the first character of this message, on their clock; reset whenever the box is emptied |
| `composeMs` | `timestamp` minus `composeStartedAt`: how long the message took to compose. A production-effort measure beside word count, and near zero for pasted text |
| `pasted` | Whether any part of the message was pasted rather than typed |
| `condition`, `block`, `gameBlock` | The game's condition and the round's block numbers, as in `trials.csv` |

## speaker_utterances.csv and speaker_utterances_filtered.csv

One row per speaker per round: the speaker's messages of that round joined in time order with ", ". The filtered file is built the same way from the messages the classifier labeled referential, and a round in which every speaker message was non-referential has no row, as a round with no speaker message has none.

| Column | Description |
|--------|-------------|
| `gameId`, `playerId` | The game and the speaker |
| `originalGroup`, `currentGroup` | The speaker's initial group and their group on this trial |
| `tangramSet`, `blockNum`, `trialNum`, `phase`, `phaseNum`, `target`, `repNum` | As in `trials.csv` |
| `utterance` | The joined messages |
| `uttLength` | Word count of the utterance |
| `condition`, `block`, `gameBlock` | The game's condition and the round's block numbers, as in `trials.csv` |
| `finalWindow` | Whether the round is in the final three blocks of its phase, counted from the number of blocks the game was designed to have (`phase1Blocks` and `phase2Blocks` in `games.csv`), so a game that stopped early contributes only the blocks of the window that it played. The endpoint similarity measures, the final-block word counts and the figures that read the end of a phase all select on this column |

## social_guesses.csv

One row per eligible listener per Phase 2 trial in the two social conditions: each listener's guess about whether the speaker belonged to their original group, with an empty guess where nobody answered.

| Column | Description |
|--------|-------------|
| `gameId`, `playerId`, `originalGroup` | The game, the listener and the listener's initial group |
| `roundId`, `blockNum`, `phase`, `phaseNum`, `target`, `tangramSet` | The round, as in `trials.csv`; `phaseNum` is always 2 |
| `currentGroup` | The listener's group on this trial |
| `speakerId` | The speaker the guess was about: the speaker of the listener's group on that trial |
| `socialGuess` | `same_group` or `different_group`; empty when no guess was submitted |
| `socialGuessCorrect` | Whether the guess was correct |
| `socialRoundScore` | Points awarded for the guess |
| `speakerWasSameGroup` | Whether the speaker belonged to the listener's original group: the ground truth `socialGuessCorrect` is judged against. The server records it only when it scores a guess, so the pipeline derives it for every opportunity from the speaker's original group and checks it against the server's record where there is one |
| `socialTimeout`, `lateSocialGuess` | Whether no guess was submitted, and whether the guess arrived after the Selection deadline (unscored) |
| `hasSpeakerMessage`, `responseOpportunity` | Whether the speaker sent a message, and whether the row counts in the social-guess accuracy denominator |
| `socialGuessSelectedAt`, `socialGuessRt` | When the listener chose the answer, on their clock, and how long after the Selection stage rendered; comparable with `selectionRt` in `trials.csv`, which shows which of the two decisions came first |
| `excluded`, `exclusionReason` | As in `trials.csv`: the guesser's own exclusion or their speaker's |
| `condition`, `block`, `gameBlock` | The game's condition and the round's block numbers, as in `trials.csv` |
| `correct` | The social-identification outcome under the response-opportunity rule: 1 for a correct guess that reached the server by its scoring cutoff, 0 for an incorrect one, no guess or a late one. Empty where the row is not an opportunity, and where an exclusion or a documented technical failure made the observation missing |
| `onTime` | Whether a scored guess reached the server by the cutoff; empty where the row is not an opportunity |
