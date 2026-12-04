---
name: run-analysis
description: Use when fitting or rerunning analyses, regenerating statistics or figure panels, tracing a reported result, or planning a Bayes-factor run.
allowed-tools: Bash, Read, Edit, Grep, Glob
---

# Run the models and write the results

`DATASET` defaults to `full`. The data-pipeline rule describes the inputs and output formats. To trace a reported statistic, look up the macro in `results/macros/index.csv`. For a figure panel, `results/plots/index.csv` names the module and files it read.

1. **Check the inputs.** Before a full run, confirm the run list, exclusions and classifier check, then run `make test DATASET=full`.

2. **Choose the run.** Preview an incremental fit with `make -n estimates`. Run `BAYES_FACTORS=never make estimates` for the frequentist analyses, preserving the previous Bayes factors. Independent scripts can run in parallel with `-j4`. To rerun every script on the existing data, preview with `make -n -W stats/config.R estimates`, then run `make -W stats/config.R estimates`. Read the warnings and the simplifications reported by `fit_progressively()`. After a failure, fix the cause and rerun the affected target.

3. **The Bayes factors.** `make bayes-factors` (or `make estimates` with the default `BAYES_FACTORS=auto`) runs `stats/primary/bayes_factors.R`, which refits the primary models in brms and takes each Bayes factor as the Savage-Dickey density ratio of the tested coefficient. The fits are cached by a hash of their data and formula in `data/full/cache/bayes_factors/` and refit only when the data change; on the 120 games the three refits took about twenty minutes, so run it detached and read the log when the cache is cold:

   ```bash
   nohup make bayes-factors > /tmp/bayes-factors.log 2>&1 &
   ```

   `auto` computes a Bayes factor for the non-significant planned contrasts, `always` for every one. The script records any warning (a sampling problem, or a posterior density at zero that the kernel estimate and the normal approximation disagree on) beside the result in `primary/bayes_factors.csv`, and the formatter writes no macro for a Bayes factor that carries one, whatever its size.

4. **Write the results.** `make report` runs the two macro writers and the figures; `make macros` or `make figures` runs one side. Then `git diff --stat results/` says which tables, macro files and figures changed; a macro that moved by more than rounding is worth a sentence in the report. A macro disappears when its analysis wrote no row or a name changed, and for the full sample the writer then stops and writes none of its files, naming the macros it would drop: read the script's output for why, and rerun with `make macros MACRO_ARGS=--allow-removed` only once the removal is intended. `make sync` copies the macros and the Illustrator exports into `writing/manuscript/`; it never touches `writing/preregistration/`, whose statistics and figures are frozen.

5. **Report**: the dataset and its game count, the Bayes-factor setting, the warnings and simplification steps worth knowing, and what changed under `results/`. The `build-report` skill takes it from there.

6. **Commit in two steps**, when asked: the code first, then the run, then `results/` on its own. Every estimates table and macro file records the commit it was written at, with `-dirty` when a tracked file outside `results/` had uncommitted changes, so a run on committed code is the one whose numbers trace to a commit; a run on uncommitted code records a dirty hash nobody can check out.
