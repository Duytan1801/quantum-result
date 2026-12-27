# Switching the bot's Discord REST calls to a Cloudflare Worker

## What a Worker can and cannot do

Be clear on this before you start:

* **Cannot** run the bot. A Discord bot needs a permanent WebSocket
  connection to the gateway; Cloudflare Workers are short-lived functions
  with no long-lived socket. The bot stays on Render.
* **Can** relay the bot's REST calls — login (`/gateway/bot`), reading
  history, sending messages — out through Cloudflare's IP instead of
  Render's shared egress IP. Those REST calls are what Discord's
  Cloudflare layer 429s (`error code: 0`) when another Render tenant
  misbehaves.

So the split is: **gateway websocket → Render directly; REST → Worker**.
Discord's gateway rarely gets the IP ban; the REST endpoints do.

## Step by step

1. **Get a free Cloudflare account** at https://dash.cloudflare.com/sign-up
   (no card needed for Workers).

2. **Install Node.js and Wrangler** on this computer:

   ```bash
   curl -fsSL https://nodejs.org/dist/v20.18.0/node-v20.18.0-linux-x64.tar.xz | tar -xJ -C /opt
   export PATH=/opt/node-v20.18.0-linux-x64/bin:$PATH
   node /opt/node-v20.18.0-linux-x64/lib/node_modules/npm/bin/npm-cli.js install -g wrangler
   /opt/node-v20.18.0-linux-x64/bin/wrangler login
   ```

   `wrangler login` opens a browser; approve it.

3. **Deploy the Worker** from this folder:

   ```bash
   cd /home/bandoc/Downloads/discord/groq-discord-bot/cloudflare_worker
   /opt/node-v20.18.0-linux-x64/bin/wrangler deploy
   ```

   It prints a URL like `https://lain-discord-relay.<your-subdomain>.workers.dev`.

4. **Smoke-test the Worker before wiring the bot to it:**

   ```bash
   curl -i https://lain-discord-relay.<your-subdomain>.workers.dev/
   curl -i https://lain-discord-relay.<your-subdomain>.workers.dev/api/v10/gateway
   ```

   You want `200 OK` with a JSON `{"url": "wss://gateway.discord.gg/..."}`.
   **If you get `429` / Cloudflare Error 1015 instead**, that Worker
   colo's Cloudflare IP is also rate-limited by Discord (a documented
   Discord/Cloudflare issue) — stop here and tell me; we try a different
   egress rather than wiring in something that fails.

5. **Point the bot at the Worker.** Set `DISCORD_API_PROXY` to the Worker
   URL on Render (dashboard → Environment, or ask me to set it via the
   Render API):

   ```
   DISCORD_API_PROXY=https://lain-discord-relay.<your-subdomain>.workers.dev
   ```

   The bot appends `/api/v10` automatically and sets
   `discord.http.Route.BASE` to it, so **all** REST calls — including
   login and `/gateway/bot` — leave via Cloudflare. No bot code changes
   needed after this.

6. **Verify:** `https://quantum-result.onrender.com/health` should show
   `"rest_relay": true`, and the Render logs should say
   `discord: REST calls via Cloudflare Worker ...`. Look for the absence
   of `429 Too Many Requests (error code: 0)` in `channel.history` calls.

## Optional: lock the relay down

Anyone with the Worker URL could use it as a Discord API relay (they
still need their own bot token). To restrict it:

```bash
/opt/node-v20.18.0-linux-x64/bin/wrangler secret put RELAY_KEY
```

Then the Worker requires `X-Relay-Key: <that value>` on every request;
tell me and I'll add that header to discord.py's client.

## Limits to know

* Free Workers: 100,000 requests/day, 10 ms CPU per request (network I/O
  is not counted). This bot makes a few thousand at most.
* Discord rate-limits Cloudflare's IP ranges in some colos (Error 1015,
  GitHub `discord/discord-api-docs#7137`). Step 4 tests this directly.
* The gateway websocket still comes from Render, so this is not a
  guaranteed end to end fix if the shared IP is ever blocked at the
  websocket level too — but it eliminates the REST 429s that were killing
  logins and history reads.
