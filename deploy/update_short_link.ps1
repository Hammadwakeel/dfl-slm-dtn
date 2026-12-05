# Point the short link https://hammadwakeel.github.io/dtn-live at the current
# Cloudflare quick-tunnel URL. The GitHub repo Hammadwakeel/dtn-live (GitHub Pages,
# branch main) holds only a redirect page; this rewrites it and pushes when the URL
# changes. Called by direct_dashboard.ps1 after the tunnel comes up.
param([Parameter(Mandatory = $true)][string]$Url)
$ErrorActionPreference = "Stop"
if ($Url -notmatch '^https://[a-z0-9-]+\.trycloudflare\.com$') { throw "unexpected tunnel URL" }
$repo = "D:\Lab\dtn-live"
if (-not (Test-Path (Join-Path $repo ".git"))) { git clone -q https://github.com/Hammadwakeel/dtn-live.git $repo }
git -C $repo pull -q --ff-only

$html = @"
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex">
<meta http-equiv="cache-control" content="no-cache">
<meta http-equiv="refresh" content="0; url=$Url/">
<title>DTN Dashboard</title>
<style>body{font-family:system-ui,sans-serif;background:#011A24;color:#fff;display:grid;place-items:center;height:100vh;margin:0}a{color:#F7E1D9}</style>
</head>
<body>
<p>Opening the DTN dashboard&hellip; <a href="$Url/">continue</a></p>
<script>location.replace("$Url/" + location.hash);</script>
</body>
</html>
"@
$index = Join-Path $repo "index.html"
$old = if (Test-Path $index) { Get-Content $index -Raw } else { "" }
if ($old -eq $html) { "short link already points at the current tunnel"; exit 0 }
[IO.File]::WriteAllText($index, $html)
git -C $repo add index.html
git -C $repo commit -q -m "Point the short link at the current tunnel"
git -C $repo push -q origin main
"short link updated"
