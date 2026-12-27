// A minimal Discord REST relay for Cloudflare Workers.
//
// The bot's gateway websocket still connects straight to Discord; this
// Worker only carries REST calls (login, history, sending), which are the
// ones getting 429'd on Render's shared IP. Every request still needs the
// bot's real Authorization header - the Worker adds no bypass.

const DISCORD_API = "https://discord.com";

export default {
  async fetch(request, env) {
    const url = new URL(request.url);

    // A plain GET to the root is a cheap health check.
    if (!url.pathname.startsWith("/api/")) {
      return new Response("Discord REST relay is up", { status: 200 });
    }

    // Optional: set RELAY_KEY as a Worker secret so only your bot can use
    // this relay. Leave it unset if you do not want to send the extra
    // header from discord.py.
    if (env.RELAY_KEY && request.headers.get("X-Relay-Key") !== env.RELAY_KEY) {
      return new Response("forbidden", { status: 403 });
    }

    // Workers cannot proxy the long-lived gateway websocket. Fail clearly
    // instead of silently breaking the handshake.
    if (request.headers.get("Upgrade") === "websocket") {
      return new Response("gateway websocket is not proxied", { status: 400 });
    }

    // Discord answers without Authorization? Let it say so itself.
    const headers = new Headers(request.headers);
    headers.delete("host");
    headers.delete("cf-connecting-ip");
    headers.delete("cf-ray");

    const target = new URL(DISCORD_API + url.pathname + url.search);
    const init = {
      method: request.method,
      headers,
      redirect: "manual",
      // Preserve Retry-After and X-RateLimit-* so discord.py backs off
      // correctly instead of hammering.
    };
    if (request.method !== "GET" && request.method !== "HEAD") {
      init.body = await request.arrayBuffer();
    }

    let resp;
    try {
      resp = await fetch(target, init);
    } catch (err) {
      return new Response("upstream error: " + String(err), { status: 502 });
    }

    // Workers transparently decompress upstream bodies, so drop the
    // upstream Content-Encoding header to avoid a mismatch.
    const out = new Headers(resp.headers);
    out.delete("content-encoding");
    return new Response(resp.body, {
      status: resp.status,
      statusText: resp.statusText,
      headers: out,
    });
  },
};
