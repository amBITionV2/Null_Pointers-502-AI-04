## run_streamlit.ps1
# Runs the Streamlit app using the project's virtual environment python.
# Usage (PowerShell):
#   ./run_streamlit.ps1

$python = "C:/Users/harsh/OneDrive/Desktop/New folder (2)/myenv/Scripts/python.exe"
if (-not (Test-Path $python)) {
    Write-Error "Python executable not found at $python. Activate your virtualenv or update the path in this script."
    exit 1
}

# Run Streamlit from the venv python; be explicit about the app path
& $python -m streamlit run "./app.py"
