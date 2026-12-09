@echo off
rem Runs serve.ps1 from any terminal (cmd, PowerShell, Git Bash) or by double-clicking.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0serve.ps1" %*
