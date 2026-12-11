<#
Uploads everything the v2 experiments need to a Google Cloud Storage bucket.
Run on the Windows PC, from the repo root, after `gcloud auth login`.

  .\scripts\gcp\upload.ps1 -Bucket my-bss-bucket [-Region europe-west4] [-WithExp]

What is uploaded (~14 GB):
  gs://<bucket>/bss/data.tar   D:\Datasets\cache_8k + Libri2Mix_clean_20260319 dev/test/metadata
  gs://<bucket>/bss/code/      this repository without .venv, .git, exp, external, data
  gs://<bucket>/bss/exp_v2/    (only with -WithExp) local exp/v2 incl. last.pt, to continue runs there
#>
param(
    [Parameter(Mandatory = $true)][string]$Bucket,
    [string]$Region = "europe-west4",
    [string]$DataRoot = "D:\Datasets",
    [switch]$WithExp,
    [switch]$SkipData
)
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path "$PSScriptRoot\..\..").Path

# 1) Bucket (same region as the VM -> no transfer fees, fast copy)
$exists = $true
try { gcloud storage buckets describe "gs://$Bucket" --format="value(name)" | Out-Null } catch { $exists = $false }
if (-not $exists -or $LASTEXITCODE -ne 0) {
    gcloud storage buckets create "gs://$Bucket" --location=$Region --uniform-bucket-level-access
}

# 2) Data: one tar (tens of thousands of small WAVs upload much faster as one file)
if (-not $SkipData) {
    $tar = Join-Path $DataRoot "bss_gcp_data.tar"
    if (-not (Test-Path $tar)) {
        Write-Host "Creating $tar ..."
        Push-Location $DataRoot
        tar.exe -cf $tar `
            cache_8k `
            Libri2Mix_clean_20260319/Libri2Mix/wav8k/min/dev `
            Libri2Mix_clean_20260319/Libri2Mix/wav8k/min/test `
            Libri2Mix_clean_20260319/Libri2Mix/wav8k/min/metadata
        Pop-Location
    }
    gcloud storage cp $tar "gs://$Bucket/bss/data.tar"
}

# 3) Code. Shell scripts must have LF line endings on Linux ("bash\r: no such file"),
#    whatever an editor or git (core.autocrlf) did to them on Windows.
Get-ChildItem "$repo\scripts\gcp\*.sh" | ForEach-Object {
    $bytes = [System.IO.File]::ReadAllBytes($_.FullName)
    $text = [System.Text.Encoding]::UTF8.GetString($bytes)
    if ($text.Contains("`r")) {
        [System.IO.File]::WriteAllBytes($_.FullName, [System.Text.Encoding]::UTF8.GetBytes($text.Replace("`r`n", "`n")))
        Write-Host "Converted to LF: $($_.Name)"
    }
}
gcloud storage rsync $repo "gs://$Bucket/bss/code" --recursive --delete-unmatched-destination-objects `
    --exclude="^(\.venv|\.git|exp|external|data|\.vscode|\.pytest_cache)/|__pycache__|\.pyc$"

# 4) Optional: local progress (last.pt etc.) to resume runs in the cloud
if ($WithExp) {
    gcloud storage rsync "$repo\exp\v2" "gs://$Bucket/bss/exp_v2" --recursive --exclude="^smoke/"
}
Write-Host "Done. Bucket: gs://$Bucket/bss/"
