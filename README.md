# Ambition

Small Streamlit diagnostic/demo app that loads a serialized model pipeline and provides a UI for running predictions.

Repository layout

- `app.py` — Streamlit app entrypoint
- `pages/diagnostic_app.py` — extra Streamlit page(s)
- `model_pipeline_10.pkl` — saved model pipeline used for inference
- `requirements.txt` — Python dependencies
- `run_streamlit.ps1` — PowerShell helper to launch Streamlit on Windows
- `test_your_values.py` — small test/demo script
- `logo.jpg` — app logo

Prerequisites

- Python 3.8+ and pip. This repo contains a `myenv` virtualenv but it is recommended to create a fresh venv.

Quick setup (PowerShell)

```powershell
# create and activate a fresh venv
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# install dependencies
pip install -r requirements.txt
```

Activate the included environment instead (optional):

```powershell
.\myenv\Scripts\Activate.ps1
```

Run the app

```powershell
# using the provided helper
.\run_streamlit.ps1

# or run directly
streamlit run app.py
```

Open the URL shown by Streamlit (normally http://localhost:8501).

Notes

- The app expects `model_pipeline_10.pkl` to be available in the repo root. If you replace it, ensure `app.py` still loads the new object correctly.
- If a package is missing, install it into the active venv: `pip install <package>` and consider updating `requirements.txt`.

If you still can't see this file in your editor after this change, run in PowerShell from the repo root:

```powershell
Get-ChildItem -Path .\Ambition -Name
ii .\Ambition\README.md
```
