# Builds the Windows app:  dist\CollectionsVoiceAgent\CollectionsVoiceAgent.exe
# Run from the project folder:  powershell -ExecutionPolicy Bypass -File .\scripts\build_exe.ps1
#   -SkipInstall           do not touch pip (use the packages already in .venv)
# Models are NOT bundled. The app downloads them on first run from its "Set up models" button.
#
# The build happens in build\stage and is then copied over dist\CollectionsVoiceAgent. Your models\, data\ and
# config.yaml in dist are never deleted, so a rebuild does not cost you the 3 GB download or your customers.

param([switch]$SkipInstall)

$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent   # this script lives in scripts\, the project is one level up
Set-Location $root

if (-not (Test-Path .venv)) { python -m venv .venv }
$py = ".\.venv\Scripts\python.exe"

if (-not $SkipInstall) {
    & $py -m pip install --quiet --upgrade pip
    # llama-cpp-python built from source with Vulkan, so the LLM runs on the AMD Radeon GPU.
    # Needs the Vulkan SDK and Visual Studio Build Tools (C++). Takes several minutes.
    $env:CMAKE_ARGS = "-DGGML_VULKAN=on"
    & $py -m pip install --force-reinstall --no-deps --no-binary llama-cpp-python "llama-cpp-python==0.3.37"
    & $py -m pip install --quiet -r requirements-dev.txt
}

# The build itself happens in build\stage, so the app may stay open meanwhile. Only the final copy into dist
# needs it closed (Windows locks the running program's files); that step checks again below.
$stage = "build\stage"
Remove-Item -Recurse -Force build -ErrorAction SilentlyContinue

& $py -m PyInstaller `
    --noconfirm --clean --windowed --name CollectionsVoiceAgent `
    --distpath $stage --workpath build\work --specpath build\work `
    --icon "$root\assets\app.ico" `
    --collect-all customtkinter `
    --collect-all faster_whisper `
    --collect-all ctranslate2 `
    --collect-all llama_cpp `
    --collect-all jinja2 `
    --collect-all piper `
    --collect-all onnxruntime `
    --collect-all sounddevice `
    --collect-all webrtcvad `
    --collect-all tzdata `
    --collect-all av `
    --collect-all pyaudiowpatch `
    --collect-all pyvirtualcam `
    --hidden-import PIL._tkinter_finder `
    --add-data "$root\native;native" `
    --hidden-import tokenizers `
    --add-data "$root\config.yaml;defaults" `
    --add-data "$root\data\borrowers.example.json;defaults\data" `
    --add-data "$root\assets;assets" `
    "$root\run_app.py"
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed (exit code $LASTEXITCODE)" }

# Replace only the program files. models\, data\ and config.yaml stay as they are.
$out = "dist\CollectionsVoiceAgent"
New-Item -ItemType Directory -Force $out | Out-Null
# Check again right before touching dist: the app may have been opened while PyInstaller was running.
# A half-copied _internal breaks the exe ("LLM error: unicode-escape"), so every step here must stop on error.
if (Get-Process CollectionsVoiceAgent -ErrorAction SilentlyContinue) {
    throw "CollectionsVoiceAgent.exe was opened during the build. Close it and run the build again (the new build is in $stage\CollectionsVoiceAgent)."
}
if (Test-Path "$out\_internal") { Remove-Item -Recurse -Force "$out\_internal" -ErrorAction Stop }   # absent on a first build
Copy-Item "$stage\CollectionsVoiceAgent\*" $out -Recurse -Force -ErrorAction Stop
New-Item -ItemType Directory -Force "$out\data" | Out-Null
# The exe shares models\, data\ and video\ with the project through links (the video helper is 7 GB and has its own Python).
foreach ($shared in "models", "video") {
    if (-not (Test-Path "$out\$shared") -and (Test-Path $shared)) {
        New-Item -ItemType Junction -Path "$out\$shared" -Target (Resolve-Path $shared).Path | Out-Null
    }
}
if (-not (Test-Path "$out\config.yaml")) { Copy-Item config.yaml "$out\config.yaml" }
if (-not (Test-Path "$out\data\borrowers.json")) { Copy-Item data\borrowers.example.json "$out\data\borrowers.json" }

Write-Host ""
Write-Host "Built: $out\CollectionsVoiceAgent.exe"
