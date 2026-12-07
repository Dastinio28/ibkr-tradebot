# Crée le venv sur un chemin COURT (piège Python Microsoft Store : pip casse au-delà
# de MAX_PATH, et AppData est virtualisé). Lance-le une fois.
$ErrorActionPreference = "Stop"
$venv = "C:\venvs\tradebot"
if (-not (Test-Path "C:\venvs")) { New-Item -ItemType Directory "C:\venvs" | Out-Null }

python -m venv $venv
& "$venv\Scripts\python.exe" -m pip install --upgrade pip
& "$venv\Scripts\python.exe" -m pip install -r "$PSScriptRoot\..\requirements.txt"
& "$venv\Scripts\python.exe" -m pip install pytest

Write-Host ""
Write-Host "OK. Utilise cet interpréteur :"
Write-Host "  $venv\Scripts\python.exe"
Write-Host ""
Write-Host "Exemples :"
Write-Host "  & '$venv\Scripts\python.exe' run.py test"
Write-Host "  & '$venv\Scripts\python.exe' run.py backtest"
Write-Host "  & '$venv\Scripts\python.exe' run.py live --dry"
