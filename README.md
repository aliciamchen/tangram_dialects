# Testing the roles of passive isolation and active social motivation in lexical variation using experimental microsocieties

This repository contains the experiment and analysis code for a study of how linguistic conventions develop within groups and change when groups interact. Participants play a tangram reference game in groups of three. The conditions vary whether groups interact in the second phase and whether participants are rewarded for identifying a speaker's group.

The study data are not included in the repository, so reproducing the analyses requires a separate copy of the dataset. The analysis results and generated figure panels are included in `results/`. The pilot analyses and the benchmark for detecting AI-assisted play are available at the git tag `pilot-archive`.

## Analysis setup

The analyses use Python 3.11 or later with [uv](https://docs.astral.sh/uv/) and R 4.5. Run these commands from the repository root to install the packages recorded in `uv.lock` and `renv.lock`:

```bash
uv sync
Rscript -e 'renv::restore()'
```

The Python unit tests can run without the study data:

```bash
make test-unit
```

To run the game, follow the separate setup instructions in [experiment/README.md](experiment/README.md).

## Reproducing the results

Place the processed dataset in `data/full/`, including the exclusion and provenance files described in the [codebook](data/README.md#using-a-dataset). Then run:

```bash
make model-inputs estimates report
```

This command builds the aggregated model inputs, fits analyses whose estimates are out of date, and generates the LaTeX statistics and figure panels in `results/`. To rerun every analysis script regardless of file modification times, use `make -W stats/config.R estimates`. Model fitting includes Bayesian models and can take tens of minutes; fitted models are cached for later runs.

If you only need to regenerate the statistics and figures from the existing estimates, run `make report`. This step needs Python and the processed dataset, including its metadata; it does not fit models or require R.

The full test suite runs with `make test`. It checks the dataset as well as the Python and R code, and also needs the anonymized raw tables and integrity-exception files listed in the codebook.

To process your own Empirica exports, follow the [dataset instructions](data/README.md#processing-exports). This step includes a message classifier that uses paid Vertex AI calls. Reusing an already processed dataset requires no API credentials or paid calls.

`make` accepts `DATASET=<name>` and defaults to `full`. Other datasets write their results to `data/<name>/results/`. Run `make help` for the complete list of commands.

## Finding the code and results

| Directory | Contents |
|---|---|
| `experiment/` | The Empirica game and its tests |
| `preprocessing/` | The code that processes exports and computes language measures |
| `stats/` | The R analysis scripts |
| `report/` | The Python code that generates LaTeX statistics and figure panels |
| `results/` | The estimates, LaTeX statistics and figure panels |
| `simulations/power_analysis/` | The sample-size simulations |
| `operations/` | The export-backup and Prolific payment tools |

The table below maps each analysis to its script and main output. Scripts are relative to `stats/`, and outputs are relative to `results/estimates/`. Each script's header describes the model and hypothesis it tests.

| Analysis | Script | Output |
|---|---|---|
| Group specificity of each game at the end of each phase, the outcome of H1, H2 and H3a | `primary/group_specificity.R` | `primary/group_specificity.csv` |
| H1 and H2: Phase 2 group specificity by condition | `primary/h1_h2.R` | `primary/h1_h2.csv` |
| H3a: Phase 1 group specificity when the social goal is anticipated | `primary/h3a.R` | `primary/h3a.csv` |
| H3b: convergence rate and early alignment in Phase 1 | `primary/h3b.R` | `primary/h3b.csv` |
| H3c: concreteness, lexical uniqueness and word frequency at the end of Phase 1 | `primary/h3c.R` | `primary/h3c.csv` |
| H4a and H4b: social-identification and referential accuracy in Phase 2 | `primary/h4.R` | `primary/h4.csv` |
| Components of social-identification accuracy: hit and false-alarm rates | `primary/h4.R` | `primary/h4_social_components.csv` |
| Bayes factors for H1, H2, H3a, H4a and H4b | `primary/bayes_factors.R` | `primary/bayes_factors.csv` |
| Sensitivity analyses of the primary tests | `primary/robustness.R` | `primary/robustness.csv` |
| Convention-formation checks: description length, accuracy and adjacent similarity over Phase 1 | `checks/convention_trends.R` | `checks/convention_trends.csv` |
| Convention-formation check: Phase 1 group specificity against a permutation baseline | `checks/phase1_group_specificity.R` | `checks/phase1_group_specificity.csv` |
| Group specificity block by block | `checks/specificity_trajectory.R` | `checks/specificity_trajectory.csv` |
| Dropout across conditions and the post-test survey | `checks/dropout_and_survey.R` | `checks/dropout_and_survey.csv` |
| Semantic change from Phase 1 to Phase 2 | `secondary/semantic_change.R` | `secondary/semantic_change.csv` |
| Referential accuracy in Phase 2 | `secondary/phase2_accuracy.R` | `secondary/phase2_accuracy.csv` |
| In-group against out-group referential accuracy | `secondary/ingroup_advantage.R` | `secondary/ingroup_advantage.csv` |
| Social accuracy and group specificity | `secondary/specificity_vs_social_accuracy.R` | `secondary/specificity_vs_social_accuracy.csv` |
| Description length in Phase 2 | `secondary/phase2_length.R` | `secondary/phase2_length.csv` |
| Exploratory utterance properties across the four conditions | `secondary/utterance_properties.R` | `secondary/utterance_properties.csv` |
| Social-identification accuracy over Phase 2 blocks, not preregistered | `secondary/social_accuracy_trend.R` | `secondary/social_accuracy_trend.csv` |
| Phase 2 group specificity in the two social conditions, not preregistered | `exploratory/social_phase2_specificity.R` | `exploratory/social_phase2_specificity.csv` |

The generated indexes in [results/macros/index.csv](results/macros/index.csv) and [results/plots/index.csv](results/plots/index.csv) identify the code and inputs behind each LaTeX statistic and figure panel.

The [data codebook](data/README.md) describes the dataset and its columns. The [power-analysis README](simulations/power_analysis/README.md) explains how to reproduce the sample-size simulations, and the [operations guide](operations/procedures.md) covers backups, payment calculations and the participant blocklist.
