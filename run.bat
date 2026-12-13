@echo off
cd /d "%~dp0"
title Photography Assistant
set "PY=python"
where python >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found in PATH.
    echo Install Python and run: python -m pip install -r requirements.txt
    pause
    exit /b 1
)

echo ============================================
echo   Photography Assistant
echo ============================================
echo   [1] Chat mode  (DeepSeek API)
echo   [2] Chat mode  (Ollama local model)
echo   [3] Search mode (offline, no API needed)
echo ============================================
set /p "MODE=Select mode (1/2/3): "

if "%MODE%"=="3" goto search
if "%MODE%"=="2" goto ollama
goto deepseek

:deepseek
if not "%DEEPSEEK_API_KEY%"=="" goto run_deepseek
echo [ERROR] DEEPSEEK_API_KEY is not configured.
echo Set it as a user environment variable, then restart this terminal.
goto end
:run_deepseek
"%PY%" main.py
goto end

:ollama
set "LLM_PROVIDER=ollama"
echo [INFO] Make sure Ollama is running on port 11434.
"%PY%" main.py
goto end

:search
"%PY%" search.py
goto end

:end
echo.
pause
