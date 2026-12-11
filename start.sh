#!/usr/bin/env bash
# Start the web app.
#   bash start.sh                  -> public https://xxxx.gradio.live link (works on phones anywhere)
#   TUNNEL=cloudflare bash start.sh -> public https://xxxx.trycloudflare.com link instead
#   TUNNEL=none bash start.sh       -> only http://<server-ip>:<mapped port for 7860>
#   APP_PASSWORD=mypass bash start.sh  (otherwise a random password is printed)
set -euo pipefail
cd "$(dirname "$0")"
TUNNEL="${TUNNEL:-gradio}"
PORT="${PORT:-7860}"
ARGS=(--port "$PORT")

if [ "$TUNNEL" = "cloudflare" ]; then
  if [ ! -x ./cloudflared ]; then
    curl -fsSL -o cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64
    chmod +x cloudflared
  fi
  ./cloudflared tunnel --no-autoupdate --url "http://localhost:$PORT" > cloudflared.log 2>&1 &
  ( for _ in $(seq 60); do
      URL=$(grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' cloudflared.log | head -1 || true)
      if [ -n "$URL" ]; then echo; echo "=====  PUBLIC LINK: $URL  ====="; echo; break; fi
      sleep 1
    done ) &
  ARGS+=(--no-share)
elif [ "$TUNNEL" = "none" ]; then
  ARGS+=(--no-share)
fi

# vast.ai sets these when the port was opened at instance creation (-p 7860:7860)
EXT_PORT_VAR="VAST_TCP_PORT_${PORT}"
if [ -n "${PUBLIC_IPADDR:-}" ] && [ -n "${!EXT_PORT_VAR:-}" ]; then
  echo
  echo "=====  DIRECT LINK (port $PORT): http://${PUBLIC_IPADDR}:${!EXT_PORT_VAR}  ====="
  echo
elif [ -n "${PUBLIC_IPADDR:-}" ]; then
  echo "NOTE: port $PORT does not seem to be forwarded on this vast.ai instance (no VAST_TCP_PORT_$PORT)."
  echo "      Ports can only be added when the instance is created. Use the public tunnel link instead."
fi

exec .venv/bin/python app.py "${ARGS[@]}"
