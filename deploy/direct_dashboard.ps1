# Serve the DTN dashboard publicly without Vercel: static_proxy.py on 127.0.0.1:8090
# (page + /api + /ws -> backend :8000) behind a Cloudflare quick tunnel.
# Run at logon by the scheduled task "DTN direct dashboard". Safe to rerun: it
# stops only its own proxy and tunnel (matched by command line) before starting.
# The current public URL is written to dtn\backend\data\public-direct-url.txt.
param([int]$Port = 8090)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$data = Join-Path $root "dtn\backend\data"
$bundle = Join-Path $data "public-direct"
$log = Join-Path $data "direct-dashboard.log"
$tunnelLog = Join-Path $data "cloudflared-direct.log"
$urlFile = Join-Path $data "public-direct-url.txt"
$cloudflared = "C:\Program Files (x86)\cloudflared\cloudflared.exe"
$python = (Get-Command python -ErrorAction Stop).Source
function Write-Log($m) { "$(Get-Date -Format s) $m" | Add-Content $log }

if (-not (Test-Path (Join-Path $bundle "index.html"))) {
    Write-Log "building the dashboard bundle"
    Push-Location (Join-Path $root "dtn\frontend")
    $env:VITE_API_BASE_URL = ""
    try { npx vite build --mode direct --outDir $bundle --emptyOutDir | Out-Null } finally { Pop-Location; Remove-Item Env:VITE_API_BASE_URL }
}

Get-CimInstance Win32_Process | Where-Object {
    ($_.Name -eq "cloudflared.exe" -and $_.CommandLine -match "127\.0\.0\.1:$Port") -or
    ($_.Name -like "python*.exe" -and $_.CommandLine -match "static_proxy\.py")
} | ForEach-Object { Write-Log "stopping old PID $($_.ProcessId)"; Stop-Process -Id $_.ProcessId -Force }
Remove-Item $urlFile -ErrorAction SilentlyContinue

$proxy = Start-Process -FilePath $python -ArgumentList "`"$root\deploy\static_proxy.py`"", "--port", $Port, "--root", "`"$bundle`"" -WindowStyle Hidden -PassThru
Write-Log "proxy PID $($proxy.Id)"

# trycloudflare.com rate-limits new quick tunnels (HTTP 429), so back off and retry.
$url = $null
for ($attempt = 1; $attempt -le 8 -and -not $url; $attempt++) {
    Remove-Item $tunnelLog -ErrorAction SilentlyContinue
    $tunnel = Start-Process -FilePath $cloudflared -ArgumentList "tunnel", "--no-autoupdate", "--url", "http://127.0.0.1:$Port" `
        -RedirectStandardError $tunnelLog -RedirectStandardOutput "$tunnelLog.out" -WindowStyle Hidden -PassThru
    Write-Log "attempt $attempt, cloudflared PID $($tunnel.Id)"
    for ($i = 0; $i -lt 45 -and -not $url; $i++) {
        Start-Sleep 2
        if (-not (Test-Path $tunnelLog)) { continue }
        $m = Select-String -Path $tunnelLog -Pattern "https://[a-z0-9-]+\.trycloudflare\.com" | Select-Object -First 1
        if ($m) { $url = $m.Matches[0].Value; break }
        if (Select-String -Path $tunnelLog -Pattern "provisioning failed" -Quiet) { break }
    }
    if (-not $url) {
        Stop-Process -Id $tunnel.Id -Force -ErrorAction SilentlyContinue
        $wait = [Math]::Min(60 * $attempt, 600)
        Write-Log "no tunnel URL; retrying in $wait s"
        Start-Sleep $wait
    }
}
if (-not $url) { Write-Log "gave up: no tunnel URL"; exit 1 }
Set-Content -Path $urlFile -Value $url -Encoding ascii
Write-Log "public URL written to public-direct-url.txt"

$redirect = Join-Path $PSScriptRoot "update_short_link.ps1"
if (Test-Path $redirect) { & $redirect -Url $url *>> $log }
