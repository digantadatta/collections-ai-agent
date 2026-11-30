# Fetches the language model from this repository's llm-weights branch (Git LFS) into models\llm\.
#   powershell -ExecutionPolicy Bypass -File .\scripts\get_llm.ps1
# It is stored in two parts (GitHub takes no file over 2 GB); they are joined and checked here.
# If GitHub's monthly LFS limit is used up, run  .\.venv\Scripts\python.exe -m collector.setup_models  instead.

param([string]$Url = "", [string]$Target = "")

$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$name = "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
$sha = "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597"
if (-not $Target) { $Target = Join-Path $root "models\llm\$name" }
if (Test-Path $Target) { Write-Host "Already there: $Target"; exit 0 }
if (-not $Url) { $Url = git -C $root remote get-url origin }
git lfs version | Out-Null
if ($LASTEXITCODE -ne 0) { throw "Git LFS is needed. Install Git for Windows (it includes Git LFS) and try again." }

$tmp = Join-Path ([IO.Path]::GetTempPath()) ("llm_" + [Guid]::NewGuid().ToString("N"))
$part = "$Target.partial"
try {
    $env:GIT_LFS_SKIP_SMUDGE = "1"
    git clone --quiet --depth 1 --single-branch --branch llm-weights $Url $tmp
    if ($LASTEXITCODE -ne 0) { throw "Could not clone the llm-weights branch from $Url" }
    Write-Host "Downloading the model (2.5 GB)..."
    git -C $tmp lfs pull
    if ($LASTEXITCODE -ne 0) { throw "The download failed (no connection, or GitHub's monthly LFS limit is used up)." }
    New-Item -ItemType Directory -Force (Split-Path $Target -Parent) | Out-Null
    $out = [IO.File]::Create($part)
    try {
        foreach ($i in 0, 1) {
            $in = [IO.File]::OpenRead((Join-Path $tmp "$name.$i.part"))
            try { $in.CopyTo($out, 4MB) } finally { $in.Dispose() }
        }
    } finally { $out.Dispose() }
    if ((Get-FileHash $part -Algorithm SHA256).Hash -ne $sha) { throw "The model does not match its checksum. Run this again." }
    Move-Item $part $Target
    Write-Host "Ready: $Target"
} finally {
    Remove-Item Env:\GIT_LFS_SKIP_SMUDGE -ErrorAction SilentlyContinue
    if (Test-Path $part) { Remove-Item -Force $part }
    if (Test-Path $tmp) { Remove-Item -Recurse -Force $tmp }
}
