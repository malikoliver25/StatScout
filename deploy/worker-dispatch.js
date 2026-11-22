// StatScout external delivery scheduler — Cloudflare Worker (free tier)
//
// WHY: GitHub's internal cron scheduler is not firing `schedule` events for this repo
// (probe-verified 2026-11-21: a */2 * * * * probe got zero runs in 12 min while
// workflow_dispatch worked; repo is active, not archived, file bytes verified on main).
// This worker calls the dispatch endpoint directly, fully bypassing the broken scheduler.
//
// DEPLOY (~5 min):
//   1. npm i -g wrangler && wrangler login
//   2. wrangler secret put GITHUB_PAT   # fine-grained PAT: this repo only, Actions:write, with expiry
//   3. wrangler deploy worker-dispatch.js --name statscout-dispatch
//   4. In the Worker dashboard → Triggers → Add Cron trigger:
//        "0 14,18,22 * * *"  and  "0 2 * * *"
//      (UTC; 9am/1pm/5pm/9pm ET in winter. In EDT summer shift -1h: "0 13,17,21 * * *", "0 1 * * *")
//
// VERIFY: after the next slot, https://github.com/malikoliver25/StatScout/actions shows a new
// run (event = workflow_dispatch from the worker). The workflow itself logs nothing special.
//
// CAVEAT: free-tier Worker cron triggers are best-effort (documented lag on */N patterns);
// at 4 fixed daily slots this is fine. For a stronger guarantee use cron-job.org calling
// this worker's URL (see cron-job-org-setup.md).

export default {
  async scheduled(event, env, ctx) {
    const res = await fetch(
      "https://api.github.com/repos/malikoliver25/StatScout/actions/workflows/daily.yml/dispatches",
      {
        method: "POST",
        headers: {
          // both `token` and `Bearer` verified HTTP 204 against this endpoint on 2026-11-21
          "Authorization": `token ${env.GITHUB_PAT}`,
          "Accept": "application/vnd.github+json",
          "X-GitHub-Api-Version": "2022-11-28",
          "User-Agent": "statscout-delivery-worker",
        },
        body: JSON.stringify({ ref: "main" }),
      }
    );
    console.log("dispatch status:", res.status, "at", new Date(event.scheduledTime).toISOString());
    if (res.status !== 204) {
      console.log("dispatch failed, body:", await res.text());
      // rethrow so the cron trigger shows as failed in the dashboard
      throw new Error(`dispatch failed: ${res.status}`);
    }
  },
};
