// StatScout slot dispatcher — Cloudflare Worker, free tier (100k req/day).
// Cron triggers POST workflow_dispatch to the private repo at the 3 daily slots.
// Env: GITHUB_PAT (classic PAT with 'workflow' scope), REPO="owner/repo", WORKFLOW_ID.
// Deploy: npx wrangler deploy  (or wrangler dev for a test)
export default {
  async scheduled(event, env, ctx) {
    const repo = env.REPO || "malikoliver25/StatScout";
    const wf = env.WORKFLOW_ID || "418967163";
    const url = `https://api.github.com/repos/${repo}/actions/workflows/${wf}/dispatches`;
    const res = await fetch(url, {
      method: "POST",
      headers: {
        "Authorization": `Bearer ${env.GITHUB_PAT}`,
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2026-03-10",
        "User-Agent": "statscout-slot-dispatcher",
      },
      body: JSON.stringify({ ref: "main" }),
    });
    console.log(`slot ${new Date(event.scheduledTime).toISOString()} -> dispatch HTTP ${res.status}`);
  },

  async fetch() {
    // health check for humans/curl — the 3 slots go through scheduled()
    return new Response("statscout-slots: cron-only worker; slots 15:30Z/19:00Z/00:30Z\n", { status: 200 });
  },
};
