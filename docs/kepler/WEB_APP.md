# Launch the ELISa web app on Kepler

This is the point-and-click interface on port **7860**, not the [Jupyter notebook server](README.md) on port 8891. It assumes you've followed the [install guide](INSTALL.md).

## 1. Start the app on Kepler

```bash
~/elisa-release-venv/bin/python - <<'PY'
from elisa.ui import launch
launch(inbrowser=False, server_name="127.0.0.1", server_port=7860, share=False)
PY
```

Leave this Kepler window running. The app listens only on Kepler's loopback interface.

## 2. Open the tunnel from Mac Terminal or Windows PowerShell

In a second terminal on your own computer:

```sh
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:7860:127.0.0.1:7860 USER@KEPLER_HOST
```

Replace `USER@KEPLER_HOST` with your usual Kepler SSH login. Leave the tunnel open.

## 3. Open the app on your computer

Go to [http://127.0.0.1:7860](http://127.0.0.1:7860). Look for **Light Curve Modeling**, **Radial Velocity Modeling**, and the fitting tabs.

- **Mac Terminal:** `open http://127.0.0.1:7860`
- **Windows PowerShell:** `Start-Process 'http://127.0.0.1:7860'`

To stop, save your work and press Ctrl+C in both windows. For [the optional dev build](DEV.md), use the separate dev environment and port 7861.
