@echo off
echo ======================================================
echo          AI Assistant Chatbox Launcher
echo ======================================================
echo.

:: Check for Python installation
where py >nul 2>nul
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Python launcher 'py' was not found!
    echo Please install Python 3.8+ and ensure it is added to your PATH.
    pause
    exit /b 1
)

:: Run unit tests
echo Running diagnostic unit tests...
py test_app.py
if %ERRORLEVEL% neq 0 (
    echo.
    echo [WARNING] Some diagnostics failed! Proceeding with caution.
    echo.
) else (
    echo [SUCCESS] All unit tests passed!
    echo.
)

:: Launch application
echo Initializing server backend (this may take a moment on first run)...
py app.py %*

if %ERRORLEVEL% neq 0 (
    echo.
    echo [ERROR] Application crashed or failed to start.
    pause
)
