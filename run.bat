@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

REM ============================================================
REM  Krea 2 (K2) - fp8 web UI launcher (16GB GPU)
REM  Double-click to start, or run:  run.bat --port 8000
REM ============================================================

REM --- Model weight paths (relative to this script's folder) ---
set "OSS_RAW=%~dp0models\raw.safetensors"
set "OSS_TURBO=%~dp0models\turbo.safetensors"

REM --- Windows: torch.compile has no triton -> run @torch.compile ops eagerly ---
set "TORCHDYNAMO_DISABLE=1"

REM --- Quieter HuggingFace warnings on Windows ---
set "HF_HUB_DISABLE_SYMLINKS_WARNING=1"

echo  OSS_RAW   = %OSS_RAW%
echo  OSS_TURBO = %OSS_TURBO%
echo.

if not exist "%OSS_RAW%" (
  echo  [warn] raw.safetensors not found yet - is it still downloading?
  echo.
)

echo  Starting K2 web UI -^> http://127.0.0.1:7860   ^(Ctrl+C to stop^)
echo.

REM --- Launch via uv if available, else fall back to the project's venv python ---
where uv >nul 2>nul
if %errorlevel%==0 (
  uv run webui.py %*
) else (
  echo  [info] 'uv' not on PATH, using .venv\Scripts\python.exe
  ".venv\Scripts\python.exe" webui.py %*
)

echo.
echo  Server stopped.
pause
