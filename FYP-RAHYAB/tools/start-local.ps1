param(
    [switch]$InstallAndOpen
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$apiDir = Join-Path $root 'backend\api'
$mobileDir = Join-Path $root 'frontend\mobile'
$python = Join-Path $apiDir '.venv\Scripts\python.exe'
$postgresRoot = Join-Path $env:LOCALAPPDATA 'RahyaabTools\PostgreSQL17\pgsql\bin'
$postgresData = Join-Path $env:LOCALAPPDATA 'RahyaabData\postgres17'
$androidSdk = Join-Path $env:LOCALAPPDATA 'Android\Sdk'
$adb = Join-Path $androidSdk 'platform-tools\adb.exe'
$logs = Join-Path $env:LOCALAPPDATA 'RahyaabTools\logs'
$apiOutLog = Join-Path $logs 'api.out.log'
$apiErrLog = Join-Path $logs 'api.err.log'
$jobsOutLog = Join-Path $logs 'jobs.out.log'
$jobsErrLog = Join-Path $logs 'jobs.err.log'
$metroOutLog = Join-Path $logs 'metro.out.log'
$metroErrLog = Join-Path $logs 'metro.err.log'

function Test-ListeningPort([int]$Port) {
    return [bool](Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue)
}

function Wait-ForUrl([string]$Url, [string]$Name) {
    for ($i = 0; $i -lt 30; $i++) {
        try {
            $response = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 2
            if ($response.StatusCode -eq 200) { return }
        } catch {
            Start-Sleep -Seconds 1
        }
    }
    throw "$Name did not become ready. See logs under $logs."
}

if (-not (Test-Path $python)) { throw "Backend environment not found: $python" }
if (-not (Test-Path (Join-Path $apiDir '.env'))) { throw 'backend/api/.env is missing; configure the local API before starting.' }
if (-not (Test-Path $postgresData)) { throw "Local PostgreSQL data directory not found: $postgresData" }

New-Item -ItemType Directory -Force -Path $logs | Out-Null
$pgCtl = Join-Path $postgresRoot 'pg_ctl.exe'
if (-not (Test-Path $pgCtl)) { throw "PostgreSQL control tool not found: $pgCtl" }

if (-not (Test-ListeningPort 5432)) {
    & $pgCtl -D $postgresData -l (Join-Path $postgresData 'server.log') start
    if ($LASTEXITCODE -ne 0) { throw 'PostgreSQL failed to start.' }
}

$startApi = -not (Test-ListeningPort 8000)
if ($startApi) {
    Start-Process -FilePath $python -ArgumentList @(
        '-m', 'uvicorn', 'rahyaab_api.main:app', '--host', '127.0.0.1', '--port', '8000'
    ) -WorkingDirectory $apiDir -RedirectStandardOutput $apiOutLog -RedirectStandardError $apiErrLog
    Wait-ForUrl 'http://127.0.0.1:8000/v1/health' 'Rahyaab API'
} else {
    $health = Invoke-WebRequest -Uri 'http://127.0.0.1:8000/v1/health' -UseBasicParsing -TimeoutSec 5
    if ($health.StatusCode -ne 200) { throw 'The existing Rahyaab API did not return HTTP 200.' }
}

$jobs = Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
    Where-Object { $_.CommandLine -match 'rahyaab_api\.jobs' }
if (-not $jobs) {
    $oldDatabaseUrl = $env:DATABASE_URL
    $oldAppEnv = $env:APP_ENV
    $oldMailTransport = $env:MAIL_TRANSPORT
    $oldMailFrom = $env:MAIL_FROM
    try {
        $env:DATABASE_URL = 'postgresql+psycopg://jobs:change-me-locally@127.0.0.1:5432/rahyaab'
        $env:APP_ENV = 'development'
        $env:MAIL_TRANSPORT = 'log'
        $env:MAIL_FROM = 'Rahyaab <no-reply@rahyaab.pk>'
        Start-Process -FilePath $python -ArgumentList @('-m', 'rahyaab_api.jobs') `
            -WorkingDirectory $apiDir -RedirectStandardOutput $jobsOutLog -RedirectStandardError $jobsErrLog
    } finally {
        if ($null -eq $oldDatabaseUrl) { Remove-Item Env:DATABASE_URL -ErrorAction SilentlyContinue } else { $env:DATABASE_URL = $oldDatabaseUrl }
        if ($null -eq $oldAppEnv) { Remove-Item Env:APP_ENV -ErrorAction SilentlyContinue } else { $env:APP_ENV = $oldAppEnv }
        if ($null -eq $oldMailTransport) { Remove-Item Env:MAIL_TRANSPORT -ErrorAction SilentlyContinue } else { $env:MAIL_TRANSPORT = $oldMailTransport }
        if ($null -eq $oldMailFrom) { Remove-Item Env:MAIL_FROM -ErrorAction SilentlyContinue } else { $env:MAIL_FROM = $oldMailFrom }
    }
}

$startMetro = -not (Test-ListeningPort 8081)
if ($startMetro) {
    $command = 'corepack pnpm start -- --port 8081'
    Start-Process -FilePath $env:ComSpec -ArgumentList @('/c', $command) -WorkingDirectory $mobileDir `
        -RedirectStandardOutput $metroOutLog -RedirectStandardError $metroErrLog
    Wait-ForUrl 'http://127.0.0.1:8081' 'Expo Metro'
}

$connectedDevices = @()
if (Test-Path $adb) {
    $deviceLines = & $adb devices
    $connectedDevices = @($deviceLines | Where-Object { $_ -match '^\S+\s+device$' })
}
if ($connectedDevices.Count -gt 0) {
    & $adb reverse tcp:8000 tcp:8000
    if ($LASTEXITCODE -ne 0) { throw 'Could not forward the API port to the Android device.' }
    & $adb reverse tcp:8081 tcp:8081
    if ($LASTEXITCODE -ne 0) { throw 'Could not forward the Metro port to the Android device.' }
}

if ($InstallAndOpen) {
    if ($connectedDevices.Count -eq 0) { throw 'Connect an Android device with USB debugging enabled first.' }
    if (-not (Test-Path $adb)) { throw "Android Debug Bridge was not found: $adb" }
    $apk = Join-Path $mobileDir 'android\app\build\outputs\apk\debug\app-debug.apk'
    if (-not (Test-Path $apk)) { throw "Debug APK not found. Build it once with: cd frontend/mobile/android; .\gradlew.bat assembleDebug" }
    & $adb install -r $apk
    if ($LASTEXITCODE -ne 0) { throw 'APK installation failed.' }
    & $adb shell monkey -p pk.rahyaab.app 1
    if ($LASTEXITCODE -ne 0) { throw 'Rahyaab could not be opened on the Android device.' }
}

Write-Host 'Rahyaab local services are ready.'
Write-Host 'API:   http://localhost:8000/v1/health'
Write-Host 'Metro: http://localhost:8081'
Write-Host "Logs:  $logs"
if ($connectedDevices.Count -eq 0) {
    Write-Host 'No Android device detected. Connect one with USB debugging, then rerun with -InstallAndOpen.'
} elseif (-not $InstallAndOpen) {
    Write-Host 'Android ports are forwarded. Run again with -InstallAndOpen to install and launch the built app.'
}
