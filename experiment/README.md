# The experiment

The experiment is an [Empirica](https://empirica.ly/) app. The React interface is in `client/`, and the server code is in `server/src/`. Settings shared by both are defined in `shared/constants.js`. The treatments are listed in `.empirica/treatments.yaml`, with two tangram sets for each condition:

| Condition | Phase 2 |
|---|---|
| `refer_separated` | Players stay in their original groups |
| `refer_mixed` | Groups are mixed |
| `social_mixed` | Groups are mixed, and listeners also identify whether speakers belong to their original group |
| `social_first` | The same task as `social_mixed`, announced before Phase 1 |

## Setup

Use Node 20 and install the [Empirica command-line tool](https://docs.empirica.ly/getting-started/setup). The project's Empirica release is recorded in `.empirica/release`. From the repository root, run:

```bash
curl -fsS https://install.empirica.dev | sh
cd experiment
npm install
npm install --prefix client
npm install --prefix server
cp .empirica/empirica.toml.example .empirica/empirica.toml
```

In `.empirica/empirica.toml`, replace the example `srtoken` and admin `password` with separate, long random values. This file is excluded from git because it contains credentials and is included in deployment bundles. The following commands assume you are in `experiment/`.

## Running locally

```bash
empirica
```

Open the admin panel at http://localhost:3000/admin and sign in as `admin` with the password you set. Create a new batch, choose a treatment and the default lobby, then start the batch. A game needs nine players.

Players join at http://localhost:3000/. To try a game on one computer, open nine tabs with different test identifiers in the URL: `http://localhost:3000/?PROLIFIC_PID=local-1` through `local-9`. These identifiers give the tabs independent player logins and fill the identifier field. Each player completes consent, the instructions and a comprehension quiz before entering the lobby. In a Prolific study, the study link supplies the real `PROLIFIC_PID`.

### Resetting local games

Stop Empirica before resetting its database. The command below deletes the saved local games and player records, so copy `.empirica/local/tajriba.json` elsewhere first if you need to keep them:

```bash
rm .empirica/local/tajriba.json
empirica
```

## Tests

Install the browser used by the end-to-end tests, then choose a test command:

```bash
npx playwright install chromium
npm run test:unit         # Server unit tests; no browser needed
npm run test:smoke        # A small set of end-to-end checks
npm run test:group1       # One test group
npm run test:holistic     # Full-length games
npm test                 # The complete suite
npm run test:report      # The HTML report
```

| Command | Coverage |
|---|---|
| `npm run test:group1` | Basic games, communication, lobby and edge cases |
| `npm run test:group2` | Interface and timing |
| `npm run test:group3` | Data integrity, conditions and score display |
| `npm run test:group4` | Inactivity, group viability and compensation |
| `npm run test:holistic` | Full games with six blocks per phase |

The other browser tests use three blocks in Phase 1 and two in Phase 2. `npm run test:group4:fast` also shortens the inactivity timers. Run groups through these npm scripts so that each starts with its server reset. Tests use ports 3000 and 8844 and clear the local database, so stop any local game first and run only one suite at a time.

For a single spec, include its setup and group explicitly, replacing `N` with the group number:

```bash
npx playwright test reset-server.setup tests/<category>/<spec>.spec.ts --project=setup-N --project=group-N --no-deps
```

## Deployment

Follow the [Empirica Ubuntu guide](https://docs.empirica.ly/guides/deploying-my-experiment/ubuntu-tutorial) to configure the host, HTTPS and the service. On the machine that builds the bundle, set `VITE_SENTRY_DSN` in the repository-root `.env` to enable error reporting. If this file does not exist, create it from `.env.example` and fill in the values you need.

Build the bundle from `experiment/`:

```bash
empirica bundle
```

To build without Sentry, use `ALLOW_NO_SENTRY=1 empirica bundle` instead. The Sentry setting is included at build time, so changing it requires a new bundle.

Set `EMPIRICA_SERVER` in your shell to the deployment host, then upload the bundle:

```bash
scp lexical-variation.tar.zst "root@${EMPIRICA_SERVER}:~/empirica/empirica.tar.zst"
```

With the service configured as in the Ubuntu guide, uploading a bundle restarts the server and ends any games in progress. Deploy before inviting participants. If you change the Empirica release, update `~/empirica/.empirica/release` on the server to match the project's release and restart the service.

Avatars are included in `client/public/avatars/`. If you change the block count, player count or avatar style, regenerate them with `node scripts/fetch-avatars.mjs` before building.

The [operations guide](../operations/procedures.md) explains how to back up exports and prepare Prolific payments.
