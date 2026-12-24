#!/bin/bash
# Start the bot, with the WARP tunnel when configured.
#
# The Render free tier shares its outbound IP with thousands of other
# tenants, and Discord rate-limits that IP by address - so the bot gets
# 429s it has done nothing to deserve and drops off Discord for minutes
# at a time. The way out is to send its Discord traffic out through a
# different IP: this tunnel is a free Cloudflare WARP account, connected
# from inside this container, which makes the bot's Discord traffic leave
# from Cloudflare's network instead of Render's.
#
# main.py probes the tunnel before logging in (see _resolve_discord_route)
# and falls back to a direct connection if the probe fails - so this can
# never leave the bot worse off than it was.
set -u

if [ -n "${WARP_PRIVATE_KEY:-}" ]; then
  echo "start.sh: WARP requested, preparing tunnel"

  if [ ! -x ./wireproxy ]; then
    echo "start.sh: wireproxy binary missing - continuing without it"
  else
    # The tunnel config is generated here from the environment so no key
    # ever lives in the repo. /tmp is private to this container.
    cat > /tmp/warp.conf <<EOF
[Interface]
PrivateKey = ${WARP_PRIVATE_KEY}
Address = ${WARP_ADDRESS:-172.16.0.2/32}
${WARP_ADDRESS6:+Address = ${WARP_ADDRESS6}}
DNS = 1.1.1.1, 1.0.0.1
MTU = 1280

[Peer]
PublicKey = ${WARP_PEER_PUBLIC}
AllowedIPs = 0.0.0.0/0, ::/0
Endpoint = ${WARP_ENDPOINT:-engage.cloudflareclient.com:2408}

[Http]
BindAddress = 127.0.0.1:1080
EOF

    ./wireproxy -c /tmp/warp.conf > /tmp/warp.log 2>&1 &
    WPID=$!
    echo "start.sh: wireproxy (pid $WPID) connecting"

    # The proxy port opens as soon as wireproxy starts, but the tunnel
    # only carries traffic once the WireGuard handshake completes. main.py
    # does the real reachability probe; this just waits for the port so
    # the proxy is listening before the bot boots.
    for i in $(seq 1 20); do
      if (echo > /dev/tcp/127.0.0.1/1080) 2>/dev/null; then
        echo "start.sh: tunnel is listening after ${i}x0.5s"
        break
      fi
      sleep 0.5
    done
  fi
else
  echo "start.sh: WARP not configured - starting without tunnel"
fi

exec python main.py
