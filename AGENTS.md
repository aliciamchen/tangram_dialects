# Agent guide

This repository contains the nine-player Empirica reference game for studying lexical variation and social signaling. The full sample and preregistration are frozen.

Start with `README.md` for setup and `make help` for pipeline commands. Read the Now section of `full-sample-todos.md` for the current article and RefBank release work. Check `decisions.md` before reopening a settled question.

## Common commands

```bash
uv sync                               # Set up the Python environment
uv run python <script>                # Use uv for project Python
make test DATASET=full                # Run the integrity, Python and R tests
make estimates && make report         # Fit out-of-date analyses and generate results
cd experiment && npm run test:unit    # Run the server unit tests
```

## Before changing files

- Read the area rule below. Procedures are in `.claude/skills/<name>/SKILL.md`. Each skill has a directory symlink in `.agents/skills/` so Codex reads the same source. `CLAUDE.md` likewise points to this guide. Keep shared instructions agent-neutral.
- Re-read files before editing. The author edits by hand and runs parallel sessions. Preserve other people's changes and leave their hunks out of your commits.
- Never read or print `.env` or `experiment/.empirica/empirica.toml`, print a Prolific participant ID, or commit a hostname, organization name or token. Use `.env.example` for variable names.
- Treat `experiment/data/<timestamp>/` as read-only. Never edit, move or delete raw exports. Keep `data/full/`, `backups/`, `data/runs/` and `data/payments/` local until the RefBank release. Run data processing, renders and manuscript work in the main checkout, which has the gitignored inputs.
- The message filter spends Vertex AI credit. State the number of calls and get the author's approval before sending any. Estimate costs from actual spend including fees, and default to the smallest scope.
- The experiment code records what ran. Change it only for tests, documentation or a future deployment. Run Playwright through the npm scripts. Disclose test edits and never change a test just to make it pass. Add a test only for a bug that occurred or a preregistered rule with an expected answer the author can check.

## Analysis, figures and writing

- The preregistered models are frozen. Do not re-audit their random effects, priors or inference policies or propose refinements. Revision decisions are in `reviews/prereg-revision-decisions.md`, and subsequent decisions are in `decisions.md`. Compare analysis changes against the committed estimates, macros and panels with `git diff results/`.
- The main manuscript source is in `writing/manuscript`. 
- Exploratory work for a later paper goes in `explore/`, a private repository with its own guide. Move work into the article or analysis pipeline only at the author's request. An unregistered comparison requested for the current article goes in `stats/exploratory/`.
- Show figure ideas as numbered candidates on an artifact page using `data/full/` and the committed estimates. Keep the builder in `reviews/atlas-build/<topic>/`. After the author picks a candidate, implement it under the figure rule. The author assembles panels from `results/plots/` in Illustrator. `make sync` copies the exports from `figures/paper_files/` and generated statistics from `results/macros/` into the manuscript.
- Each directory in `writing/` is a gitignored Overleaf project synced through Dropbox. Leave the preregistration's text, models and figures frozen. Apply agreed article edits in the TeX source and use generated macros for statistics. 

## Working with the author

- Present decisions as a numbered list. Give the recommendation and reason for each, and mark optional items. Explain mechanisms in language a researcher can follow.
- Verify behavior and counts at the source. Use the installed `@empirica/core` for Empirica behavior (treat it as unmaintained), Prolific records for Prolific facts, and exports for counts. Use Context7 for current package documentation. Identify inferences and verify findings from other sessions. When you find an error, check your other work for the same mistake.
- For long runs, give a time estimate, capture output with `tee` in a stable file and suggest work to do meanwhile. Detach runs over ten minutes with `nohup`.
- Report changes beyond the request, what remains uncommitted and what comes next. If code changes span several areas, suggest commits grouped by area.

## Commits and handoff

- In interactive sessions, commit on `main` only when asked. The author handles publication. For unattended work, including cloud sessions, worktrees and self-contained assignments, use `agent/<topic>`, commit there, push the branch and open a draft pull request. Never push to `main`, force-push or merge a pull request. Before committing, say what is uncommitted.
- Use conventional commits with a lowercase imperative subject and no trailing period. Add a body only when the diff does not explain why.
- Keep the Now section of `full-sample-todos.md` current by editing its bullets in place. Record deferred items there. Append a dated section for each piece of work with what changed, what was checked and what remains open.
- Index each decision in its group in `decisions.md` in the same session. Include the date, choice, alternative, reason, where it applies and a pointer to the record. Move decisions found in notes or comments into the index with a pointer back. Keep open questions last.
- Public docs describe setup, inputs, commands and outputs for reviewers and the author's future self. Keep project state, history and private paths out of them. Comments and docstrings describe current behavior. Use sentence case, US spelling, the native R pipe `|>` and letters-only LaTeX macro names.

## Area rules

Rules cover conventions shared across files. Put details specific to one file in its docstring or a comment by the relevant code.

| Rule | Covers |
|------|--------|
| `.claude/rules/architecture.md` | the experiment: server callbacks, client, identity masking, exit routing |
| `.claude/rules/testing.md` | the Playwright suite and server unit tests |
| `.claude/rules/sentry.md` | error monitoring in the client |
| `.claude/rules/data-pipeline.md` | datasets, pipeline steps, the analysis scripts and the report layer, the definitions that are easy to get wrong |
| `.claude/rules/figures.md` | the article's figures: the module contract, the look, panels assembled by hand and the settled conventions |
| `.claude/rules/message-filter.md` | the LLM message filter |
| `.claude/rules/operations.md` | payments, blocklist and the other Prolific tooling |
| `.claude/rules/python-env.md` | uv and the Python environment |
