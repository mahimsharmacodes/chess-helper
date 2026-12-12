# Creates the Python environment and downloads Stockfish into this folder.
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
Set-Location $PSScriptRoot

$url = 'https://github.com/official-stockfish/Stockfish/releases/download/sf_19/stockfish-windows-x86-64-universal.zip'
$sha256 = '3c8bf1f9ea66a09350a40df4f632288285ac206d99f33ab5842c408fc30b48a7'

if (-not (Test-Path '.venv\Scripts\python.exe')) {
    Write-Host 'Creating the Python environment...'
    python -m venv .venv
    if ($LASTEXITCODE) { throw 'Could not create the environment. Is Python 3.10 or newer installed?' }
}
Write-Host 'Installing Python packages...'
& '.venv\Scripts\python.exe' -m pip install --disable-pip-version-check -q -r requirements.txt
if ($LASTEXITCODE) { throw 'Installing the Python packages failed.' }

if (Get-ChildItem engine -Recurse -Filter 'stockfish*.exe' -ErrorAction SilentlyContinue) {
    Write-Host 'Stockfish is already here.'
} else {
    Write-Host 'Downloading Stockfish 19 (about 80 MB)...'
    New-Item -ItemType Directory -Force engine | Out-Null
    $zip = 'engine\stockfish.zip'
    Invoke-WebRequest $url -OutFile $zip -UseBasicParsing
    if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne $sha256) {
        Remove-Item $zip
        throw 'The Stockfish download does not match its checksum, so it was deleted.'
    }
    Expand-Archive $zip engine -Force
    Remove-Item $zip
}
Write-Host 'Done. Run start.bat to begin.'
