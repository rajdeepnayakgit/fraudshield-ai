# Run in PowerShell from the extracted FraudShield AI directory.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
  throw "Install Docker Desktop for Windows and start it first."
}
if (-not (Test-Path ".env")) {
  $bytes = New-Object byte[] 24
  $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
  try { $rng.GetBytes($bytes) } finally { $rng.Dispose() }
  $password = -join ($bytes | ForEach-Object { $_.ToString("x2") })
  Set-Content -Path ".env" -Value "POSTGRES_PASSWORD=$password" -Encoding ascii
}
if (Select-String -Path ".env" -Pattern "REPLACE_WITH_RANDOM_HEX" -Quiet) {
  throw "Replace the example password in .env with a generated random hex value."
}
Write-Host "Starting FraudShield AI (synthetic demo only). After it starts, open http://localhost:8000"
docker compose up --build
