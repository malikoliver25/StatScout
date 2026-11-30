# External scheduler for StatScout (replaces GitHub cron — proven unreliable on this repo)

GitHub's `schedule:` events never re-registered to the new slot times on this repo (toggles didn't
swap them; runs kept firing at the old pattern). Manual `workflow_dispatch` works instantly, so the
fix is: an external free cron POSTs `workflow_dispatch` at the three slot times.

## Slots (UTC = ET+5 in winter)
- 15:30Z = 10:30am ET
- 19:00Z = 2:00pm ET
- 00:30Z = 7:30pm ET
(Monday backtest 13:00Z and 1st-of-month rollover 09:00Z can be added the same way; both jobs already
accept `workflow_dispatch`.)

## Option A — cron-job.org (free, no code)
1. cron-job.org → create account → Cronjobs → New cronjob.
2. URL: `https://api.github.com/repos/malikoliver25/StatScout/actions/workflows/418967163/dispatches`
3. Method POST. Headers:
   - `Authorization: Bearer <PAT with workflow scope>`
   - `Accept: application/vnd.github+json`
   - `X-GitHub-Api-Version: 2026-11-28`
4. Body: `{"ref":"main"}`
5. Schedule: `30 15 * * *`, `0 19 * * *`, `30 0 * * *` (three jobs).

## Option B — Cloudflare Worker (free tier)
Deploy a Worker with cron triggers `30 15 * * *`, `0 19 * * *`, `30 0 * * *` whose `scheduled`
handler does the same POST with the PAT in `env.GITHUB_PAT`. (The old worker-dispatch.js pattern.)

## PAT
Create at github.com → Settings → Developer settings → Personal access tokens (classic) → scope
`workflow` only. Store it as a secret in cron-job.org / Worker env — never in the repo.

## Verification (zero cost)
After setup: `gh api repos/malikoliver25/StatScout/actions/runs?created=>2026-11-30T15:00:00Z`
— a `workflow_dispatch` run at ~15:30Z means it's live.

## Auxiliary jobs (optional)
The picks run fires on every dispatch. To also run the Monday record card or monthly rollover,
add a second cron job with body `{"ref":"main","inputs":{"job":"backtest"}}` (or `"rollover"`).

## Option B is now code — Cloudflare Worker in this repo
`deploy/worker/` contains a ready-to-deploy Worker (`worker.js` + `wrangler.toml`) whose cron
triggers are exactly the three slots (`30 15 * * *`, `0 19 * * *`, `30 0 * * *`). Deploy:
`cd deploy/worker && npx wrangler login && npx wrangler secret put GITHUB_PAT && npx wrangler deploy`
(free tier, 100k req/day). This is the sleep-proof option: the Mac can be asleep, GitHub runs the
pipeline. The local launchd job (`com.statscout.slot.plist`) remains as the awake-Mac path; the
workflow's concurrency group dedupes if both fire.

## Option B is now code — Cloudflare Worker in this repo
`deploy/worker/` contains a ready-to-deploy Worker (`worker.js` + `wrangler.toml`) whose cron
triggers are exactly the three slots (`30 15 * * *`, `0 19 * * *`, `30 0 * * *`). Deploy:
`cd deploy/worker && npx wrangler login && npx wrangler secret put GITHUB_PAT && npx wrangler deploy`
(free tier, 100k req/day). Sleep-proof: the Mac can be asleep, GitHub runs the pipeline.
The local launchd job (`com.statscout.slot.plist`) stays as the awake-Mac path; the workflow's
concurrency group dedupes if both fire.
