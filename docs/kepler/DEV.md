# Optional: install ELISa dev alongside the release

This adds `~/elisa-dev-venv`; it does not replace `~/elisa-release-venv` or change PHOEBE. The install uses the upstream `dev` branch, which contains [the CPU blackbody speedup](https://github.com/mikecokina/elisa/pull/33).

## Install on Kepler

```bash
mkdir -p ~/elisa-kepler-kit && cd ~/elisa-kepler-kit &&
base=https://raw.githubusercontent.com/paulnord/elisa/kepler-local-instructions/docs/kepler &&
curl -fL -O "$base/install_elisa_dev.sh" &&
bash ./install_elisa_dev.sh
```

The installer adds the **ELISa (dev)** Jupyter kernel for this account. In a [Jupyter session](README.md), select that kernel to use the dev build.

## Run the dev web app on Kepler

```bash
~/elisa-dev-venv/bin/python - <<'PY'
from elisa.ui import launch
launch(inbrowser=False, server_name="127.0.0.1", server_port=7861, share=False)
PY
```

In Mac Terminal or Windows PowerShell, use your usual Kepler SSH login:

```sh
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:7861:127.0.0.1:7861 USER@KEPLER_HOST
```

Open [http://127.0.0.1:7861](http://127.0.0.1:7861). The release web app can stay on port 7860.
