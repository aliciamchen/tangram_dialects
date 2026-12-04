# Power analysis

These simulations estimate power for the contrast between the mixed and separated conditions using the six-player, full-feedback games from Boyce et al. (2024). Whole games represent the mixed condition. For the separated condition, each simulated game combines two trios drawn from different games.

## Rendering the plots

Install [Quarto](https://quarto.org/docs/get-started/) and restore the R packages using the [analysis setup instructions](../../README.md#analysis-setup). The intermediate tables are included in the repository, so you can render the power curves without downloading the source data or fitting the models again. Run this command from the repository root:

```bash
quarto render simulations/power_analysis/power_analysis_plots.Qmd
```

The HTML output is written to `simulations/power_analysis/_output/`, which is excluded from git because it can be regenerated.

## Regenerating the tables

The setup notebook also needs the project's Python environment, plus Jupyter, seaborn and pyreadr. The command below supplies those additional packages for the run using [uv's `--with` option](https://docs.astral.sh/uv/guides/scripts/#running-a-script-with-dependencies). Quarto uses [Jupyter to execute the Python notebook](https://quarto.org/docs/computations/python.html).

From the repository root, run:

```bash
uv run --with jupyter --with seaborn --with pyreadr quarto render simulations/power_analysis/power_analysis_setup.Qmd
quarto render simulations/power_analysis/power_analysis_plots.Qmd
```

The setup notebook downloads the source data, embeds the descriptions and writes `pairwise_mixed.csv` and `pairwise_separate.csv`. It then calls `fit_models.R`, which writes `results_mixed.csv` and `results_separate.csv`. These files are written beside the notebooks and replace the included tables.

To refit the models from the existing pairwise tables without rerunning the Python notebook, use:

```bash
Rscript simulations/power_analysis/fit_models.R
```
