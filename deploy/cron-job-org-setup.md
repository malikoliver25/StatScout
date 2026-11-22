# StatScout external delivery scheduler — cron-job.org (free tier, no code)
#
# 1. Create a free account at https://cron-job.org and add a cron job:
#    - URL:      https://api.github.com/repos/malikoliver25/StatScout/actions/workflows/daily.yml/dispatches
#    - Method:   POST
#    - Headers:  Authorization: token <PAT with `workflow` scope>   # both token and Bearer verified HTTP 204 on 2026-11-21
#                Accept: application/vnd.github+json
#                Content-Type: application/json
#                X-GitHub-Api-Version: 2022-11-28
#    - Body:     {"ref":"main"}
#    - Schedule: 50 13 * * *  (8:50am ET -> digest lands 9am)   — add more jobs:
#                50 17 * * *  (12:50pm ET -> lands 1pm)
#                50 21 * * *  (4:50pm ET -> lands 5pm)
#                50 1  * * *  (8:50pm ET -> lands 9pm)
#    (UTC times; in EDT summer shift -1h. GitHub cron is UTC-fixed too.)
#
# 2. PAT: github.com → Settings → Developer settings → Personal access tokens (classic)
#    → Generate → scope: `workflow` only. Store it as the Bearer token above.
#
# Why: GitHub's internal scheduler stopped firing `schedule` events for this repo
# (probe-verified 2026-11-21: */2 cron, zero runs; manual dispatch works). This bypasses it entirely.
#
# Verify: after the first scheduled fire, check https://github.com/malikoliver25/StatScout/actions
# for a new run with event = workflow_dispatch (external) — that's the worker's, distinct from schedule.
