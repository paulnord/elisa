# Launch the ELISa web app on Kepler

This is the point-and-click app, not the [Jupyter notebook server](README.md). Choose the version you already installed:

| Version | Python environment | App port | Setup |
| --- | --- | --- | --- |
| ELISa 1.0.0 | `~/elisa-release-venv` | **7860** | [Release install guide](INSTALL.md) |
| ELISa dev | `~/elisa-dev-venv` | **7861** | [Dev install guide](DEV.md) |

## 0. Sign in to Kepler

In Mac Terminal or Windows PowerShell, run:

```sh
ssh phoebe@kepler.valpo.edu
```

If you use a different Kepler account, replace `phoebe` with your username.

## 1. Start the app on Kepler

Run **one** of these in your Kepler SSH session and leave it open. Each app listens on Kepler's loopback interface only.

**ELISa 1.0.0**
```bash
~/elisa-release-venv/bin/python - <<'PY'
from elisa.ui import launch
launch(inbrowser=False, server_name="127.0.0.1", server_port=7860, share=False)
PY
```

**ELISa dev**
```bash
~/elisa-dev-venv/bin/python - <<'PY'
from elisa.ui import launch
launch(inbrowser=False, server_name="127.0.0.1", server_port=7861, share=False)
PY
```

## 2. Open the matching tunnel from your Mac or Windows PC

Keep the **first SSH connection** open with the server running on Kepler. Open a **new terminal window on your own computer**:

- **Mac Terminal:** press **Command+N**.
- **Windows Terminal:** press **Ctrl+Shift+N**. Or open **PowerShell** again from the Start menu.

Run the following `ssh -N -L ...` command in that new window. It starts a **second, separate SSH connection** to Kepler for the tunnel. Do not run it at the Kepler prompt in the first window. Replace `USER@KEPLER_HOST` with your usual Kepler SSH login.

**ELISa 1.0.0**
```sh
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:7860:127.0.0.1:7860 USER@KEPLER_HOST
```

**ELISa dev**
```sh
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:7861:127.0.0.1:7861 USER@KEPLER_HOST
```

Leave the tunnel open. Silence after login is normal.

## 3. Open the app in your local browser

- **ELISa 1.0.0:** [http://127.0.0.1:7860](http://127.0.0.1:7860)
- **ELISa dev:** [http://127.0.0.1:7861](http://127.0.0.1:7861)

Look for **Light Curve Modeling**, **Radial Velocity Modeling**, and the fitting tabs. The two versions can run side by side on their separate ports. To stop a version, save your work and press **Ctrl+C** in its app and tunnel windows.
