#!/usr/bin/env bash
# Launch only on Kepler's loopback address. Use an SSH tunnel to connect.
set -euo pipefail
if [[ $(hostname -s | tr '[:upper:]' '[:lower:]') != kepler ]]; then
  echo 'Run this on Kepler, not on your laptop.' >&2
  exit 1
fi
if (( $# > 1 )); then
  echo "Usage: bash $0 [port]" >&2
  exit 2
fi
port=${1:-8891}
if [[ ! "$port" =~ ^[0-9]{1,5}$ ]] || (( 10#$port < 1024 || 10#$port > 65535 )); then
  echo 'Choose a port from 1024 to 65535.' >&2
  exit 2
fi
port=$((10#$port))
unset PYTHONPATH PYTHONHOME
venv="$HOME/elisa-release-venv"
[[ -x "$venv/bin/jupyter-notebook" ]] ||
  { echo 'First run: bash ~/install_elisa.sh' >&2; exit 1; }
mkdir -p "$HOME/elisa-notebooks"
cd "$HOME/elisa-notebooks"
exec "$venv/bin/jupyter-notebook" --no-browser --ip=127.0.0.1 \
  --port="$port" --ServerApp.port_retries=0
