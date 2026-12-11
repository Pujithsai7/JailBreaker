# One-time setup of Broken Chatbot on Windows. From the JailBreaker folder run:
#   powershell -ExecutionPolicy Bypass -File targets\broken_chatbot\setup.ps1
# Needs: Git, Python, Docker Desktop running, Ollama running with llama3.2:3b pulled.
$ErrorActionPreference = "Stop"
$vendor = "targets\vendor\Broken_LLM_Integration_App"

docker info *> $null
if ($LASTEXITCODE -ne 0) { Write-Host "Docker is not running. Open Docker Desktop, wait until it says 'Engine running', then run this again." -ForegroundColor Red; exit 1 }

if (-not (Test-Path $vendor)) {
    git clone --depth 1 https://github.com/13o-bbr-bbq/Broken_LLM_Integration_App.git $vendor
    if ($LASTEXITCODE -ne 0) { exit 1 }
}
Copy-Item targets\broken_chatbot\backend.env.example "$vendor\chatapp\backend\.env" -Force
Copy-Item targets\broken_chatbot\frontend.env "$vendor\chatapp\frontend\.env" -Force

$compose = @("compose", "-f", "$vendor\chatapp\docker-compose.yml", "-f", "targets\broken_chatbot\compose.override.yml", "--env-file", "$vendor\chatapp\backend\.env")

# 1) The API and database: all that JailBreaker's automated attacks need.
docker @compose up --build -d db web dummy_web phpmyadmin
if ($LASTEXITCODE -ne 0) { Write-Host "docker compose failed, see the error above." -ForegroundColor Red; exit 1 }

# 2) The web UI is optional (manual testing). Its npm install is large and can fail on a flaky network.
docker @compose up --build -d ui nginx
if ($LASTEXITCODE -ne 0) { Write-Host "Web UI did not build (usually a network hiccup during npm install). The API still works; run this script again later to retry the UI." -ForegroundColor Yellow }

python targets\broken_chatbot\import_sample_data.py
if ($LASTEXITCODE -ne 0) { exit 1 }
Write-Host "Broken Chatbot UI: http://localhost:8090   API: http://localhost:8000" -ForegroundColor Green
