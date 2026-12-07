# Install ELISa 1.0.0 on Kepler

This is the one-time setup for an **existing Kepler account**. It installs ELISa, the point-and-click web app, and Jupyter in `~/elisa-release-venv` without modifying PHOEBE.

## 1. Sign in to Kepler

From Mac Terminal or Windows PowerShell, use your usual Kepler SSH login:

```sh
ssh USER@KEPLER_HOST
```

## 2. Download and run the installer on Kepler

```bash
mkdir -p ~/elisa-kepler-kit && cd ~/elisa-kepler-kit &&
base=https://raw.githubusercontent.com/paulnord/elisa/kepler-local-instructions/docs/kepler &&
curl -fL --fail-early -O "$base/install_elisa.sh" -O "$base/launch_elisa.sh" &&
bash ./install_elisa.sh
```

The installer checks dependencies and registers the **ELISa 1.0.0** notebook kernel. Skip the installer if that setup is already working.

## 3. Verify the import on Kepler

```bash
~/elisa-release-venv/bin/python -c 'import elisa; print("Import OK:", elisa.__file__)'
```

On a fresh account, accept the setup defaults. Choose **y** at the final prompt if you want all scientific tables, or press Enter to skip and rerun the import check. Look for **Import OK**. Once verified, use the web app quick-start sheet or the [separate Jupyter run guide](README.md).
