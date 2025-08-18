@echo off
setlocal
REM Обход ExecutionPolicy для PowerShell-скрипта
powershell -ExecutionPolicy Bypass -File "scripts/one_click_setup.ps1"
pause


