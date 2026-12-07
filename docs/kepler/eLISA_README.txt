ELISa ON KEPLER
===============

Use an existing Kepler account. In Mac Terminal or Windows PowerShell:

    ssh phoebe@kepler.valpo.edu

Use your own Kepler username instead of phoebe if applicable.
Commands marked KEPLER run inside that SSH session. Commands marked LOCAL
run in a separate terminal on your Mac or Windows PC.

QUICK REFERENCE
---------------
Stable point-and-click app:  http://127.0.0.1:7860
Dev point-and-click app:     http://127.0.0.1:7861
Jupyter notebooks:           http://127.0.0.1:8891

Each address requires the matching SSH tunnel below. Keep the Kepler
server and the tunnel running in separate windows.

PDF GUIDES
----------
Install ELISa on Kepler:
    https://github.com/paulnord/elisa/blob/kepler-local-instructions/docs/kepler/Install_ELISa_Web_App_on_Kepler.pdf

Launch the point-and-click web app (stable and dev):
    https://github.com/paulnord/elisa/blob/kepler-local-instructions/docs/kepler/Launch_ELISa_Web_App_on_Kepler.pdf

Run ELISa in Jupyter:
    https://github.com/paulnord/elisa/blob/kepler-local-instructions/docs/kepler/Launch_ELISa_Jupyter_on_Kepler.pdf

On Kepler, keep local copies in ~/elisa-kepler-kit/.

ONE-TIME SETUP (KEPLER; SKIP IF ALREADY INSTALLED)
------------------------------------------------
    mkdir -p ~/elisa-kepler-kit && cd ~/elisa-kepler-kit &&
    base=https://raw.githubusercontent.com/paulnord/elisa/kepler-local-instructions/docs/kepler &&
    curl -fL --fail-early -O "$base/install_elisa.sh" -O "$base/launch_elisa.sh" &&
    bash ./install_elisa.sh

This installs ELISa 1.0.0 with its web app and Jupyter in
~/elisa-release-venv. It does not change PHOEBE.

To install the optional dev version alongside 1.0.0, in the same directory:

    base=https://raw.githubusercontent.com/paulnord/elisa/kepler-local-instructions/docs/kepler
    curl -fL -O "$base/install_elisa_dev.sh" && bash ./install_elisa_dev.sh

The dev build uses ~/elisa-dev-venv. No need to delete the release.

First run on a new account: accept the ELISa setup defaults. Choose whether
to download the scientific tables. If you skip them and the app returns
to the prompt, rerun the launch command. A later model may need tables.

POINT-AND-CLICK APP: STABLE
-------------------------
KEPLER:
    ~/elisa-release-venv/bin/python -c 'from elisa.ui import launch; launch(inbrowser=False, server_name="127.0.0.1", server_port=7860, share=False)'

LOCAL (Mac Terminal or Windows PowerShell):
    ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:7860:127.0.0.1:7860 phoebe@kepler.valpo.edu

Open http://127.0.0.1:7860 in your local browser.

POINT-AND-CLICK APP: DEV
----------------------
KEPLER:
    ~/elisa-dev-venv/bin/python -c 'from elisa.ui import launch; launch(inbrowser=False, server_name="127.0.0.1", server_port=7861, share=False)'

LOCAL:
    ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:7861:127.0.0.1:7861 phoebe@kepler.valpo.edu

Open http://127.0.0.1:7861 in your local browser.

JUPYTER NOTEBOOKS
----------------
KEPLER:
    bash ~/elisa-kepler-kit/launch_elisa.sh

If the launcher lives directly in your home directory, use:
    bash ~/launch_elisa.sh

LOCAL:
    ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:8891:127.0.0.1:8891 phoebe@kepler.valpo.edu

Open http://127.0.0.1:8891 and enter the token shown in the Kepler window.
Choose the ELISa 1.0.0 or ELISa (dev) kernel. A normal Jupyter dashboard
is expected. Keep local backups of files in ~/elisa-notebooks.

SSH tunnels normally sit quietly after login. To stop, save your work
and press Ctrl+C in both the corresponding Kepler and tunnel windows.

All instructions and PDFs:
https://github.com/paulnord/elisa/tree/kepler-local-instructions/docs/kepler
