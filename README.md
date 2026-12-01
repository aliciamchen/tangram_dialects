# Testing the roles of passive isolation and active social motivation in lexical variation using experimental microsocieties

This repository holds the experiment, the data pipeline and the analyses for a preregistered study of how linguistic conventions diverge between groups. Nine participants play a tangram reference game in three groups of three. In Phase 1 each group describes and identifies the same tangrams among themselves. In Phase 2 the groups are either kept apart (`refer_separated`), mixed so that listeners hear speakers from other groups (`refer_mixed`), mixed and rewarded for identifying whether a speaker came from their own group (`social_mixed`), or told about that reward before the game begins (`social_first`). The preregistration is a Stage 1 manuscript and is frozen.

The full sample, 120 started games collected in 31 Prolific sessions between 2026-09-22 and 2026-10-08, is not in the repository: the processed data exist only in the author's checkout, so the analyses can be read here but not run from a clone. The results are: every estimates table, macro file and figure under `results/` is committed, and each records the git commit of the code that produced it. The pilot the preregistration reports on and the LLM benchmark behind its check for AI-assisted play are at the git tag `pilot-archive`.

## How the pieces fit together

The work runs in one direction, from the game to the article, and each step has its own directory and its own `make` verb:

```
experiment/   the Empirica game, which writes an export zip per session
     │   make data        preprocessing/ (Python) turns the exports into one dataset
     ▼
data/full/    the dataset: hand-written inputs at the top, generated files one level down
     │   make test        the integrity suite checks the dataset against the design and the raw tables
     │   make estimates   stats/ (R) fits one script per analysis and writes its estimates
     ▼
results/      the estimates tables, and from them
     │   make report      report/ (Python) writes the macros and draws the figures
     │   make sync        copies the macros and figures into the Overleaf project
     ▼
writing/manuscript/   the article reads the macros and the figures
```

The analyses are R scripts in `stats/`, one per preregistered analysis, grouped as the preregistration groups them (`checks/`, `primary/`, `secondary/`, and `exploratory/` for a comparison the article reports that the preregistration does not name). Each fits its models, prints them and writes what it estimated as a tidy table to `results/estimates/`; a script that builds on another's estimates reads them from there rather than refitting. `report/` then formats the results: two writers turn the estimates and the processed tables into the `\newcommand` macros the manuscript reads, so that no statistic is ever typed in, and one module per figure in `report/figures/` draws the panels that are assembled into the article's figures in Illustrator.

Each part has its own documentation. [`data/README.md`](data/README.md) describes the layout of a dataset and every column of its tables. The header of `stats/config.R` describes how the analysis scripts are built, and the docstring of `report/figures/__init__.py` the contract a figure module follows. [`experiment/README.md`](experiment/README.md) covers running, testing and deploying the game, [`operations/procedures.md`](operations/procedures.md) how the Prolific sessions were run, and [`simulations/power_analysis/README.md`](simulations/power_analysis/README.md) the sample-size justification. `make help` lists every target.

## Where each analysis is

Every analysis takes the same path: a script in `stats/` reads tables of the dataset, fits its model and writes what it estimated to `results/estimates/`, and the header of the script states the model and the prediction it tests. The table follows that path for each analysis, named as the preregistration names it. A model that more than one script fits has a single fitting function in `stats/R/`, which is why the sensitivity analyses and the Bayes factors are computed on the same models as the primary tests. In the last two columns, a path under `tables/`, `measures/` or `model_inputs/` is in `data/full/`, and a path under `checks/`, `primary/`, `secondary/` or `exploratory/` is in `results/estimates/`. The content-word versions of H1 to H3b, the preregistered check on the similarity measure, are rows of the same estimates tables as the tests.

| Analysis | Script in `stats/` | Model in `stats/R/` | Reads | Writes |
|---|---|---|---|---|
| Group specificity of each game at the end of each phase, the outcome of H1, H2 and H3a | `primary/group_specificity.R` | `game_specificity_table()` in `group_specificity.R` | `measures/pairwise_similarities.csv` | `primary/group_specificity.csv` |
| H1 and H2: Phase 2 group specificity by condition | `primary/h1_h2.R` | `fit_h12()` in `contrasts.R` | `primary/group_specificity.csv` | `primary/h1_h2.csv` |
| H3a: Phase 1 group specificity when the social goal is anticipated | `primary/h3a.R` | `fit_h3a()` in `contrasts.R` | `primary/group_specificity.csv` | `primary/h3a.csv` |
| H3b: convergence rate and early alignment in Phase 1 | `primary/h3b.R` | `fit_h3b()` in `convergence.R` | `model_inputs/within_group_block_means.csv` | `primary/h3b.csv` |
| H3c: concreteness, lexical uniqueness and word frequency at the end of Phase 1 | `primary/h3c.R` | `fit_h3c()` in `properties.R` | `model_inputs/final_phase_properties.csv` | `primary/h3c.csv` |
| H4a and H4b: social-identification and referential accuracy in Phase 2 | `primary/h4.R` | `H4_FORMULA` and `h4_specs()` in `contrasts.R` | `tables/social_guesses.csv`, `tables/trials.csv` | `primary/h4.csv` |
| Components of social-identification accuracy: hit and false-alarm rates | `primary/h4.R` | none, a description | `tables/social_guesses.csv` | `primary/h4_social_components.csv` |
| Bayes factors for H1, H2, H3a, H4a and H4b | `primary/bayes_factors.R` | `bayes_factors.R`, on the models above | as those tests | `primary/bayes_factors.csv` |
| Sensitivity analyses of the primary tests | `primary/robustness.R` | the functions above | as those tests | `primary/robustness.csv` |
| Convention-formation checks: description length, accuracy and adjacent similarity over Phase 1 | `checks/convention_trends.R` | stated in the script | `tables/speaker_utterances_filtered.csv`, `tables/trials.csv`, `measures/adjacent_similarities.csv` | `checks/convention_trends.csv` |
| Convention-formation check: Phase 1 group specificity against a permutation baseline | `checks/phase1_group_specificity.R` | `compute_group_specificity()` in `group_specificity.R` | `measures/pairwise_similarities.csv` | `checks/phase1_group_specificity.csv` |
| Group specificity block by block | `checks/specificity_trajectory.R` | `block_specificity_table()` in `group_specificity.R` | `measures/block_pairwise_similarities.csv` | `checks/specificity_trajectory.csv` |
| Dropout across conditions and the post-test survey | `checks/dropout_and_survey.R` | `differential_dropout_tests()` in `attrition.R`, and the survey tests in the script | `tables/players.csv`, `tables/games.csv`, `tables/exit_survey.csv` | `checks/dropout_and_survey.csv` |
| Semantic change from Phase 1 to Phase 2 | `secondary/semantic_change.R` | stated in the script | `measures/phase_change_similarities.csv` | `secondary/semantic_change.csv` |
| Referential accuracy in Phase 2 | `secondary/phase2_accuracy.R` | stated in the script | `tables/trials.csv` | `secondary/phase2_accuracy.csv` |
| In-group against out-group referential accuracy | `secondary/ingroup_advantage.R` | stated in the script | `model_inputs/ingroup_advantage.csv` | `secondary/ingroup_advantage.csv` |
| Social accuracy and group specificity | `secondary/specificity_vs_social_accuracy.R` | `fit_game_level()` in `contrasts.R` | `tables/social_guesses.csv`, `primary/group_specificity.csv` | `secondary/specificity_vs_social_accuracy.csv` |
| Description length in Phase 2 | `secondary/phase2_length.R` | stated in the script | `tables/speaker_utterances_filtered.csv` | `secondary/phase2_length.csv` |
| Exploratory utterance properties across the four conditions | `secondary/utterance_properties.R` | `fit_h3c()` in `properties.R` | `model_inputs/final_phase_properties.csv` | `secondary/utterance_properties.csv` |
| Social-identification accuracy over Phase 2 blocks, not preregistered | `secondary/social_accuracy_trend.R` | stated in the script | `tables/social_guesses.csv` | `secondary/social_accuracy_trend.csv` |
| Phase 2 group specificity in the two social conditions, not preregistered | `exploratory/social_phase2_specificity.R` | `fit_game_level()` in `contrasts.R` | `primary/group_specificity.csv` | `exploratory/social_phase2_specificity.csv` |

Two generated tables carry the path on to the article. `results/macros/index.csv` has a row for every macro the manuscript can quote, with its value, the estimates table and the row of it that the value was read from, and the script that wrote that table; for a descriptive statistic it names the function of `report/descriptives.py` that computed it. `results/plots/index.csv` has a row for every panel, with the module in `report/figures/` that draws it, the data files the module read, and whether the Illustrator document that assembles the article's figures links the panel. `make report` rewrites both from what the code read as it ran, so neither can name a source the code did not use.

## Setup

Node 20 and [Empirica](https://empirica.ly/) run the experiment. Python 3.11 or later with [uv](https://docs.astral.sh/uv/) and R 4.5 with renv run the analyses.

```bash
curl -fsS https://install.empirica.dev | sh   # Empirica
cd experiment && npm install && cd ..          # the game and its Playwright tests
uv sync                                        # Python
Rscript -e 'renv::restore()'                   # R
```

The analyses need no credentials. Running or deploying the experiment and the Prolific tooling read a `.env` file at the repository root, created with `cp .env.example .env` and filled in, and running the game locally needs `experiment/.empirica/empirica.toml`, created from its example with fresh random values; both are gitignored because they hold a hostname, an organization name and tokens. Contributors should also run `git config core.hooksPath .githooks`: the pre-commit hook refuses a commit that stages a participant identifier and runs the tests for whatever the commit touches. GitHub Actions runs the server unit tests and the Python unit tests on every push.

## Reproducing the results

```bash
make test                             # the integrity suite on the dataset, the Python unit tests and the R tests
make model-inputs estimates report    # from the processed tables: the model inputs, every estimates table, the macros and the figures
```

The results reproduce from the processed tables alone. With a dataset's `tables/`, `classifier/` and `measures/` directories under `data/full/`, the second command rebuilds everything downstream into `results/`, to be compared with the committed versions. Only the model fitting needs R; `make report` on its own, which writes the macros and draws the figures from the committed estimates, needs just the Python environment. The steps before the tables need the raw exports under `experiment/data/`, which identify participants and are not committed, and Vertex AI credit for the message filter; `make measures`, which recomputes the similarity tables and description properties, needs the sentence-transformer model and takes a few minutes. The scripts take `--dataset <name>` and `make` takes `DATASET=<name>`, both defaulting to `full`; any other dataset keeps its results inside its own directory, so a trial run never touches the committed ones.
