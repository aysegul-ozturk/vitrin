#!/usr/bin/env bash
# Give the local demo a public https link (Cloudflare quick tunnel).
#
#   make api      # start the stack first
#   make share    # prints https://<random>.trycloudflare.com; Ctrl+C closes it
#
# Only the demo (port 8501) is exposed: not the API, Grafana or Prometheus.
# The link works while this command and the stack run, and changes every
# time. No Cloudflare account is needed. Downloads cloudflared on first use
# into ~/.local/bin (Homebrew no longer has bottles for macOS 14).
set -euo pipefail

PORT="${PORT:-8501}"
BIN_DIR="${BIN_DIR:-$HOME/.local/bin}"
RELEASES=https://github.com/cloudflare/cloudflared/releases/latest/download

find_cloudflared() {
  command -v cloudflared 2>/dev/null || { [[ -x "$BIN_DIR/cloudflared" ]] && echo "$BIN_DIR/cloudflared"; } || true
}

install_cloudflared() {
  local os arch
  os=$(uname -s | tr '[:upper:]' '[:lower:]')
  arch=$(uname -m)
  case "$arch" in x86_64) arch=amd64 ;; aarch64|arm64) arch=arm64 ;; esac
  mkdir -p "$BIN_DIR"
  echo "downloading cloudflared ($os/$arch) to $BIN_DIR" >&2
  if [[ "$os" == darwin ]]; then
    curl -fsSL "$RELEASES/cloudflared-darwin-$arch.tgz" | tar -xz -C "$BIN_DIR" cloudflared
  else
    curl -fsSL -o "$BIN_DIR/cloudflared" "$RELEASES/cloudflared-$os-$arch"
  fi
  chmod +x "$BIN_DIR/cloudflared"
  echo "$BIN_DIR/cloudflared"
}

if ! curl -fs -o /dev/null "http://localhost:$PORT/_stcore/health"; then
  echo "nothing is answering on localhost:$PORT; start the stack with: make api" >&2
  exit 1
fi

CLOUDFLARED=$(find_cloudflared)
[[ -n "$CLOUDFLARED" ]] || CLOUDFLARED=$(install_cloudflared)

echo "opening a tunnel to localhost:$PORT; the public link appears below (look for trycloudflare.com)"
exec "$CLOUDFLARED" tunnel --no-autoupdate --url "http://localhost:$PORT"
