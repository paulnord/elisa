# Run ELISa in Jupyter on Kepler

**On Kepler already?** [Plain-text quick reference: eLISA_README.txt](eLISA_README.txt)

| Guide | Instructions | PDF |
| --- | --- | --- |
| One-time ELISa installation | [Install guide](INSTALL.md) | [Install PDF](Install_ELISa_Web_App_on_Kepler.pdf) |
| Point-and-click web app | [Web app guide](WEB_APP.md) | [Web app PDF](Launch_ELISa_Web_App_on_Kepler.pdf) |
| Jupyter notebooks | Below | [Jupyter PDF](Launch_ELISa_Jupyter_on_Kepler.pdf) |
| Optional side-by-side dev build | [Dev guide](DEV.md) | |

For a Kepler account with ELISa, Jupyter, and `launch_elisa.sh` already set up. Commands marked **Kepler** run in your SSH session; commands marked **local** run on your Mac or Windows PC.

## 0. Sign in to Kepler

In Mac Terminal or Windows PowerShell, run:

```sh
ssh phoebe@kepler.valpo.edu
```

If you use a different Kepler account, replace `phoebe` with your username.

## 1. Start Jupyter on Kepler

```bash
bash ~/elisa-kepler-kit/launch_elisa.sh
```

If the launcher is in your Kepler home directory instead, use `bash ~/launch_elisa.sh`. Leave the Kepler session open; Jupyter prints a URL with a private login token.

## 2. Open the tunnel on your Mac or Windows PC

Keep the **first SSH connection** open with the server running on Kepler. Open a **new terminal window on your own computer**:

- **Mac Terminal:** press **Command+N**.
- **Windows Terminal:** press **Ctrl+Shift+N**. Or open **PowerShell** again from the Start menu.

Run the following `ssh -N -L ...` command in that new window. It starts a **second, separate SSH connection** to Kepler for the tunnel. Do not run it at the Kepler prompt in the first window.

```sh
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8891:127.0.0.1:8891 USER@KEPLER_HOST
```

Replace `USER@KEPLER_HOST` with your usual Kepler SSH login. Leave the tunnel window open; it normally displays nothing after login.

## 3. Open Jupyter in your local browser

Go to [http://127.0.0.1:8891](http://127.0.0.1:8891). Enter the token printed in the Kepler window and select the **ELISa 1.0.0** kernel.

- **Mac Terminal:** `open http://127.0.0.1:8891`
- **Windows PowerShell:** `Start-Process 'http://127.0.0.1:8891'`

Notebooks live in `~/elisa-notebooks` on Kepler. Keep local copies of your work. If port 8891 is in use, pass `8892` to the launcher, then use 8892 in both positions in the tunnel command and in the browser address. To stop, save your work and press **Ctrl+C** in both terminals.
