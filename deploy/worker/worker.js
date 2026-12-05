// StatScout slot dispatcher — Cloudflare Worker, free tier (100k req/day).
// Cron triggers POST workflow_dispatch to the private repo at the 3 daily slots.
// Env: GITHUB_PAT (classic PAT with 'workflow' scope), REPO="owner/repo", WORKFLOW_ID.
// Deploy: npx wrangler deploy  (or wrangler dev for a test)
//
// Hardened: only the cron path dispatches. No public mutating endpoints.
export default {
  async _dispatch(env, ref) {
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
      body: JSON.stringify({ ref: ref || "main" }),
    });
    const body = await res.text();
    return { status: res.status, body: body.slice(0, 200) };
  },

  async scheduled(event, env, ctx) {
    const r = await this._dispatch(env);
    console.log(`slot ${new Date(event.scheduledTime).toISOString()} -> dispatch HTTP ${r.status} body=${r.body}`);
  },

  async fetch(request, env) {
    // read-only introspection, no secrets exposed in responses beyond run metadata
    const u = new URL(request.url);
    if (u.pathname === "/runs") {
      const repo = env.REPO || "malikoliver25/StatScout";
      const r = await fetch(`https://api.github.com/repos/${repo}/actions/runs?per_page=${u.searchParams.get("n") || 20}`, {
        headers: { "Authorization": `Bearer ${env.GITHUB_PAT}`, "Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2026-03-10", "User-Agent": "statscout-slot-dispatcher" }
      });
      const j = await r.json();
      const rows = (j.workflow_runs || []).map(w => ({ created: w.created_at, name: w.name, status: w.status, conclusion: w.conclusion, id: w.id, event: w.event, sha: (w.head_sha || "").slice(0, 10) }));
      return new Response(JSON.stringify(rows, null, 1), { status: 200, headers: { "Content-Type": "application/json" } });
    }
    if (u.pathname === "/file") {
      // 2026-12-05: this endpoint reads PRIVATE repo files with the worker's GITHUB_PAT — it must
      // never be publicly reachable. Require the DEBUG_SECRET wrangler secret as a bearer token.
      const auth = request.headers.get("Authorization") || "";
      if (!env.DEBUG_SECRET || auth !== `Bearer ${env.DEBUG_SECRET}`) return new Response("unauthorized", { status: 401 });
      const repo = env.REPO || "malikoliver25/StatScout";
      const path = u.searchParams.get("path") || "";
      if (!/^[\w./-]+$/.test(path) || path.includes("..")) return new Response("bad path", { status: 400 });
      const r = await fetch(`https://api.github.com/repos/${repo}/contents/${path}?ref=main`, { headers: { "Authorization": `Bearer ${env.GITHUB_PAT}`, "Accept": "application/vnd.github.raw", "X-GitHub-Api-Version": "2026-03-10", "User-Agent": "statscout-slot-dispatcher" } });
      const t = await r.text();
      return new Response(t, { status: r.status, headers: { "Content-Type": "text/plain" } });
    }
    // health check for humans/curl — the 3 slots go through scheduled()
    return new Response("statscout-slots: cron-only worker; slots 15:30Z/19:00Z/00:30Z\n", { status: 200 });
  },
};
