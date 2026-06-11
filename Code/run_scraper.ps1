param(
    [string]$TokenFile = ".\api_list.txt"
)

if (Test-Path $TokenFile) {
    Write-Host "Using tokens from $TokenFile"
    python .\scraper5.0.py
    exit $LASTEXITCODE
}

if ($env:EDSTEM_API_KEYS) {
    Write-Host "Using EDSTEM_API_KEYS environment variable"
    python .\scraper5.0.py
    exit $LASTEXITCODE
}

Write-Host "No API tokens found. Create api_list.txt or set EDSTEM_API_KEYS environment variable."
exit 1
