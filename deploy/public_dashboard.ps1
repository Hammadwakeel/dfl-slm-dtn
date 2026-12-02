# Expose the local backend through a Cloudflare quick tunnel and point the public
# Vercel dashboard (dtn-dashboard.vercel.app) at it.
#
# A quick tunnel gets a new *.trycloudflare.com URL every time cloudflared starts, so
# this script starts the tunnel, reads its URL, checks the backend through it and, when
# the URL changed, rebuilds the frontend and redeploys it with Vercel /api rewrites to
# the new URL. Run it at logon (scheduled task "DTN public tunnel") or by hand.
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File deploy\public_dashboard.ps1 [-ForceDeploy]
#
# The bearer DTN_API_TOKEN is never part of the build; the dashboard asks for it at sign-in.
param([switch]$ForceDeploy)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$dataRoot = Join-Path $repoRoot "dtn\backend\data"
$frontend = Join-Path $repoRoot "dtn\frontend"
$deployDir = Join-Path $dataRoot "public-dashboard"
$tunnelLog = Join-Path $dataRoot "cloudflared.log"
$urlFile = Join-Path $dataRoot "public-tunnel-url.txt"
$cloudflared = "C:\Program Files (x86)\cloudflared\cloudflared.exe"
$vercelProject = '{"projectId":"prj_vwutJA8exi9CDuNGtHBAXYH8Dlo5","orgId":"team_ebNpz3opYiUb8yfInpo0LRue","projectName":"dtn-dashboard"}'

function Write-Step([string]$message) { Write-Output "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $message" }

# 1. one quick tunnel to the backend: stop any earlier one this script started
Get-CimInstance Win32_Process -Filter "Name='cloudflared.exe'" |
    Where-Object { $_.CommandLine -match 'tunnel .*--url http://127\.0\.0\.1:8000' } |
    ForEach-Object { Stop-Process -Id $_.ProcessId -Force -Confirm:$false }
if (Test-Path $tunnelLog) { Remove-Item $tunnelLog -Force -Confirm:$false }
$tunnel = Start-Process -FilePath $cloudflared `
    -ArgumentList "tunnel --no-autoupdate --url http://127.0.0.1:8000" `
    -RedirectStandardError $tunnelLog -WindowStyle Hidden -PassThru
Write-Step "cloudflared started (PID $($tunnel.Id))"

$url = $null
$deadline = (Get-Date).AddSeconds(90)
while (-not $url -and (Get-Date) -lt $deadline) {
    Start-Sleep -Seconds 2
    if ($tunnel.HasExited) { throw "cloudflared exited (code $($tunnel.ExitCode)); see $tunnelLog" }
    $match = Select-String -Path $tunnelLog -Pattern 'https://[a-z0-9-]+\.trycloudflare\.com' -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($match) { $url = $match.Matches[0].Value }
}
if (-not $url) { throw "no trycloudflare URL within 90 s; see $tunnelLog" }
Write-Step "tunnel URL $url"

# 2. the backend must answer through the tunnel (new hostnames take a few seconds in DNS)
$healthy = $false
$deadline = (Get-Date).AddSeconds(180)
while (-not $healthy -and (Get-Date) -lt $deadline) {
    try { $healthy = (Invoke-RestMethod -Uri "$url/healthz" -TimeoutSec 10).status -eq "ok" } catch { Start-Sleep -Seconds 5 }
}
if (-not $healthy) { throw "backend did not answer through $url/healthz within 180 s (is the backend up?)" }
Write-Step "backend answers through the tunnel"

# 3. redeploy the dashboard only when the URL changed
$previous = if (Test-Path $urlFile) { (Get-Content $urlFile -Raw).Trim() } else { "" }
if ($previous -eq $url -and -not $ForceDeploy) {
    Write-Step "dashboard already points at this URL; no redeploy"
    exit 0
}

$wsUrl = $url -replace '^https://', 'wss://'
# mode "public" reads .env.public.local (git-ignored); an empty VITE_API_BASE_URL makes the
# dashboard call /api on its own origin, which Vercel rewrites to the tunnel
Set-Content -Path (Join-Path $frontend ".env.public.local") -Encoding ascii -Value @(
    "VITE_API_BASE_URL=",
    "VITE_WS_BASE_URL=$wsUrl"
)
Push-Location $frontend
$ErrorActionPreference = "Continue"
try {
    & npx tsc -b 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { throw "tsc failed" }
    & npx vite build --mode public --outDir $deployDir --emptyOutDir 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { throw "vite build failed" }
}
finally { Pop-Location; $ErrorActionPreference = "Stop" }

# never ship the token: fail if the bundle contains it
$envLine = Select-String -Path (Join-Path $repoRoot ".env") -Pattern '^DTN_API_TOKEN=(.+)$' | Select-Object -First 1
if ($envLine) {
    $token = $envLine.Matches[0].Groups[1].Value.Trim()
    if ($token -and (Select-String -Path (Join-Path $deployDir "*") -Pattern $token -SimpleMatch -Quiet -ErrorAction SilentlyContinue)) {
        throw "the build contains DTN_API_TOKEN; not deploying"
    }
    $assets = Join-Path $deployDir "assets"
    if ($token -and (Test-Path $assets) -and (Select-String -Path (Join-Path $assets "*") -Pattern $token -SimpleMatch -Quiet)) {
        throw "the build contains DTN_API_TOKEN; not deploying"
    }
}

$vercelJson = @"
{
  "rewrites": [
    { "source": "/api/:path*", "destination": "$url/api/:path*" },
    { "source": "/healthz", "destination": "$url/healthz" },
    { "source": "/((?!assets/).*)", "destination": "/index.html" }
  ],
  "headers": [
    { "source": "/(.*)", "headers": [ { "key": "X-Robots-Tag", "value": "noindex" }, { "key": "Referrer-Policy", "value": "no-referrer" } ] }
  ]
}
"@
Set-Content -Path (Join-Path $deployDir "vercel.json") -Encoding ascii -Value $vercelJson
New-Item -ItemType Directory -Force (Join-Path $deployDir ".vercel") | Out-Null
Set-Content -Path (Join-Path $deployDir ".vercel\project.json") -Encoding ascii -Value $vercelProject

Push-Location $deployDir
# the Vercel CLI reports progress on stderr, which PowerShell 5.1 turns into errors under "Stop"
$ErrorActionPreference = "Continue"
try {
    & npx --yes vercel@latest deploy --prod --yes 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE -ne 0) { throw "vercel deploy failed" }
}
finally { Pop-Location; $ErrorActionPreference = "Stop" }
Set-Content -Path $urlFile -Encoding ascii -Value $url
Write-Step "dashboard redeployed against $url"
