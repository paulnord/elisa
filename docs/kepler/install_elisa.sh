#!/usr/bin/env bash
# Install the published ELISa release with its web app and Jupyter in the current account.
set -euo pipefail
if [[ $(hostname -s | tr '[:upper:]' '[:lower:]') != kepler ]]; then
  echo 'Run this on Kepler, not on your laptop.' >&2
  exit 1
fi
unset PYTHONPATH PYTHONHOME
venv="$HOME/elisa-release-venv"
release='elisa[ui] @ git+https://github.com/mikecokina/elisa.git@7de5396ebbe8bf26f9e75a7cdf039eacc3991adf'
if [[ ! -e "$venv" && ! -L "$venv" ]]; then
  base=""
  for candidate in "${ELISA_PYTHON:-}" python3.14 python3.13 python3.12 python3.11 python3; do
    [[ -n "$candidate" ]] || continue
    if command -v "$candidate" >/dev/null 2>&1 &&
       "$candidate" -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then
      base="$candidate"
      break
    fi
  done
  [[ -n "$base" ]] || { echo 'Python 3.11 or newer is required.' >&2; exit 1; }
  "$base" -m venv "$venv"
fi
py="$venv/bin/python"
[[ -x "$py" && -f "$venv/pyvenv.cfg" && ! -L "$venv" ]] ||
  { echo "Not an ordinary virtual environment: $venv" >&2; exit 1; }
command -v git >/dev/null || { echo 'Git is required on Kepler.' >&2; exit 1; }
"$py" -m pip install --upgrade pip
"$py" -m pip install "$release" notebook ipykernel
"$py" -m pip check
"$py" -m ipykernel install --prefix "$venv" --name elisa-release --display-name 'ELISa 1.0.0'
mkdir -p "$HOME/elisa-notebooks"
printf '%s\n' 'Installed ELISa, its web app, and Jupyter. On a fresh account, run the interactive import check from the instruction sheet.'
