# Run ELISa 1.0.0 in Jupyter on Kepler

You need an existing Kepler login. The installer uses a separate Python environment in your account and leaves PHOEBE untouched. Replace `USER@KEPLER_HOST` with the **same username and host you already use to SSH into Kepler**. If you use a campus VPN to reach Kepler, connect it first.

## 1. Download the scripts and install once

**Already logged in to Kepler?** Download the two scripts there directly. This creates `~/elisa-kepler-kit` and preserves any scripts already there:

```bash
mkdir -p ~/elisa-kepler-kit
cd ~/elisa-kepler-kit
base=https://raw.githubusercontent.com/paulnord/elisa/kepler-local-instructions/docs/kepler
for f in install_elisa.sh launch_elisa.sh; do
  [ -e "$f" ] || curl -fL --retry 2 -o "$f" "$base/$f" || break
done
bash ./install_elisa.sh
```

Later, launch with `bash ~/elisa-kepler-kit/launch_elisa.sh`. If you prefer to copy the scripts from your laptop instead, use the steps below.

On your **Mac (Terminal)** or **Windows PC (PowerShell)**, save both scripts in Downloads and copy them to Kepler:

```sh
cd ~/Downloads
scp install_elisa.sh launch_elisa.sh USER@KEPLER_HOST:
ssh USER@KEPLER_HOST
```

Now at the **Kepler shell** run:

```bash
bash ~/install_elisa.sh
~/elisa-release-venv/bin/python -c 'import elisa; print("Import OK:", elisa.__file__)'
```

On a fresh account, answer **y** to the setup wizard and press Enter to accept the default locations. Answer **y** at the final download prompt if you want all the scientific tables. To skip the full download and add only what your model needs, press Enter there and rerun the import check. Installation is verified when it prints **Import OK**.

Optional downloads from the **Kepler shell** if you skipped the full download:

```bash
# Limb-darkening tables
~/elisa-release-venv/bin/python -c 'import elisa; elisa.download_manager.download_van_hamme()'
# CK04 atmosphere models, only if you plan to use them
~/elisa-release-venv/bin/python -c 'import elisa; elisa.download_manager.download_ck04()'
```

## 2. Launch each time, from Kepler

```bash
bash ~/launch_elisa.sh
```

Keep this window open. Jupyter listens only on Kepler's loopback address, at port **8891**, and prints a URL containing a private login token.

## 3. Open an SSH tunnel, from your Mac or Windows PC

In a **second local** Terminal or PowerShell window, run:

```sh
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8891:127.0.0.1:8891 USER@KEPLER_HOST
```

Leave this window open, too. Sitting quietly after login is normal. If PowerShell cannot find `ssh` or `scp`, enable Windows' **OpenSSH Client** optional feature or ask campus IT.

## 4. Open localhost in your local browser

Go to **<http://127.0.0.1:8891>** and paste the token from the Kepler window, or paste the full token URL there if its address is already `127.0.0.1:8891` or `localhost:8891`.

- **Mac Terminal:** `open http://127.0.0.1:8891`
- **Windows PowerShell:** `Start-Process 'http://127.0.0.1:8891'`

In Jupyter, select the **ELISa 1.0.0** kernel. Upload or open your notebook in that window; notebooks are stored under `~/elisa-notebooks` on Kepler. Download copies of your work rather than relying on server backups.

If **8891 is already in use**, run `bash ~/launch_elisa.sh 8892` and replace both instances of 8891 in the tunnel command and in the browser address. To stop, save your notebooks and press **Ctrl+C** in the Kepler window and the tunnel window.

Sources: [ELISa 1.0.0 release](https://github.com/mikecokina/elisa/tree/7de5396ebbe8bf26f9e75a7cdf039eacc3991adf) · [Running Jupyter](https://docs.jupyter.org/en/stable/running.html).
