# StatScout external delivery scheduler — Cloudflare Worker (free tier)
#
# Deploy: https://dash.cloudflare.com → Workers & Pages → Create Worker → paste this,
#         add a Worker route or just call the worker URL from cron-job.org.
# Schedule via Worker "Triggers" → Cron (e.g. "0 14,18,22 * * *" and "0 2 * * *" for 9a/1p/5p/9p ET winter).
#
# Env/secret: set WORKER env var GITHUB_PAT to a PAT with `workflow` scope (github.com → Settings →
# Developer settings → PAT (classic) → scope: workflow). Repo must be the one the PAT can dispatch.
#
# This is independent of GitHub's internal cron scheduler (which is currently not firing
# scheduled runs for this repo — probe-verified 2026-11-21), while `workflow_dispatch` works.

export default {
  async scheduled(event, env, ctx) {
    const res = await fetch(
      "https://api.github.com/repos/malikoliver25/StatScout/actions/workflows/daily.yml/dispatches",
      {
        method: "POST",
        headers: {
          "Authorization": `token ${env.GITHUB_PAT}`  # both token and Bearer are accepted (verified 204 both) — token is the classic-safe form,
          "Accept": "application/vnd.github+json",
          "X-GitHub-Api-Version": "2022-11-28",
          "User-Agent": "statscout-delivery-worker",
        },
        body: JSON.stringify({ ref: "main" }),
      }
    );
    console.log("dispatch status:", res.status);
    if (res.status !== 204) {
      console.log("body:", await res.text());
    }
  },
};
