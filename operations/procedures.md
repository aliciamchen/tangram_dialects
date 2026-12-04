# Operations tools

These tools back up Empirica exports, count games and prepare Prolific payments. Recruitment, study approvals and payments are handled on the Prolific website. The payment script reads Prolific records; the blocklist script is the only tool that changes them.

Run the commands below from the repository root. `DATASET=full` selects the study dataset; replace `full` with your dataset name when working with other data.

## Setup

Install the Python dependencies with `uv sync`. For commands that access Prolific or the experiment host, create a repository-root `.env` from `.env.example` if you do not already have one. Set only the values needed by the tools you use:

| Setting | Used by |
|---|---|
| `EMPIRICA_SERVER` | The export-backup script, which connects over SSH |
| `PROLIFIC_TOKEN` | The payment and blocklist scripts |

The backup script needs SSH access as `root` to a host with Empirica installed in `~/empirica`. The [experiment README](../experiment/README.md#deployment) describes deployment. The `.env` file, raw exports and payment outputs are excluded from git because they contain credentials or participant identifiers.

## Backing up exports

To save one export and a copy of the server log:

```bash
bash operations/copy_tajriba.sh --once
```

To repeat the backup every five minutes, run `bash operations/copy_tajriba.sh` without `--once`. Keep the computer awake while the loop is running. Exports are saved to `experiment/data/<timestamp>/empirica-export-<timestamp>.zip`, with a server log beside each export. The loop stops after three consecutive backup failures.

The [data codebook](../data/README.md#processing-exports) explains how to register exports in a dataset and process them. To prepare a backup containing the final export of each server period and all server logs, first inspect the selection, then copy it:

```bash
uv run python operations/final_exports.py --dataset full --dry-run
make final-exports DATASET=full
```

This writes `backups/final_exports/`, including a manifest, and leaves the original exports in place.

## Counting games

```bash
make tally DATASET=full
```

This reads `data/full/tables/games.csv` and `players.csv` and reports started and intact games by condition and tangram set. It marks the treatment with the fewest started games as the next one to run. The targets are specific to this study: 30 started games per condition, split equally between tangram sets. No Prolific access is needed.

## Preparing payments

```bash
make payments DATASET=full
```

This reads the original export ZIPs listed in `data/full/runs.txt` and checks Prolific submissions and previous bonus payments. It calculates outstanding performance bonuses, partial pay, lobby pay and overtime. The rates and completion codes come from `experiment/shared/constants.js`; the overtime threshold is defined in `operations/payments.py`.

The output is written to `data/payments/full/`, with one directory per study. Review the files before making payments:

| File | Contents |
|---|---|
| `<study>/status.csv` | Each participant's amount owed, previous payments, submission status and any reason payment is not ready |
| `<study>/1_main.csv` | Performance bonuses, partial pay and lobby pay, formatted for the bulk bonus box |
| `<study>/2_overtime.csv` | Overtime payments in the same format |
| `summary.csv` | Totals and submission-status checks by study |
| `unexplained.csv` | Previous payments that the script could not reconcile |
| `repeats.csv` | Participants found in more than one session |
| `blocklist_ids.txt` | Participants who should be excluded from future sessions |

The payment files contain `participant_id,amount` rows without a header and are only written when payments are ready. After resolving any flagged rows, paste `1_main.csv` and then `2_overtime.csv` into the corresponding study's bulk bonus form. Rerun the command after paying to check what remains owed. Each run replaces the output directory, so keep any manual notes elsewhere. The script itself does not approve submissions or send payments.

For a study that the exports do not identify, pass its ID explicitly. To inspect exports without contacting Prolific, use `--offline`, which writes no payment paste files:

```bash
uv run python operations/payments.py --dataset full --study <study-id> <export.zip>
uv run python operations/payments.py --dataset full --offline <export.zip>
```

Both commands accept multiple export paths. Corrections belong in `data/<name>/payment_adjustments.csv`, with columns `playerId,adjustment,reason`. The supported adjustment, `restore_bonus`, restores a forfeited bonus for an inactivity removal; `playerId` is the Empirica identifier. Games excluded from analysis are still included in payment calculations.

## Updating the participant blocklist

On Prolific, create a participant group named `Played the game` and configure future scheduling surveys to exclude it. After generating the payment files, preview the additions:

```bash
make sync-blocklist DATASET=full SYNC_ARGS=--dry-run
```

To apply them, run:

```bash
make sync-blocklist DATASET=full
```

The script asks for confirmation before adding members. It never removes members, and additions immediately affect studies that exclude the group. The list includes participants who started a game, failed the quiz or received the social-first instructions, plus pilot participants when those exports are available. Other lobby timeouts and overflow arrivals remain eligible.

## Tests

```bash
make test-ops
```

These tests use local fixtures and require neither study data nor API credentials.
