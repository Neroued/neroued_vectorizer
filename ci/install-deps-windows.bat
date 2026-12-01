@echo off
setlocal enabledelayedexpansion

REM ── CI dependency installer for Windows ─────────────────────────────────────
REM
REM ── OpenCV + lcms2 via vcpkg (Release only, full codec parity: PNG/JPEG/WebP/TIFF) ──

if defined VCPKG_INSTALLATION_ROOT (
    set "VCPKG=%VCPKG_INSTALLATION_ROOT%\vcpkg"
) else if exist "C:\vcpkg\vcpkg.exe" (
    set "VCPKG=C:\vcpkg\vcpkg"
) else (
    echo Cloning vcpkg ...
    git clone --depth 1 https://github.com/microsoft/vcpkg.git C:\vcpkg
    call C:\vcpkg\bootstrap-vcpkg.bat -disableMetrics
    set "VCPKG=C:\vcpkg\vcpkg"
)

echo Installing OpenCV and lcms2 via vcpkg (Release only, minimal features) ...
"%VCPKG%" install "opencv4[core,jpeg,png,webp,tiff]:x64-windows-release" "lcms:x64-windows-release" --host-triplet=x64-windows-release
if errorlevel 1 exit /b 1

echo === Windows dependency installation complete ===
