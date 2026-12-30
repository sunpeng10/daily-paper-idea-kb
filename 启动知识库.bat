@echo off
cd /d "%~dp0"
chcp 65001 >nul
title Daily Paper Idea Viewer

where node >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Node.js not found. Please install Node.js 18+ first.
    pause
    exit /b 1
)

node scripts\serve.mjs --open
if errorlevel 1 pause
