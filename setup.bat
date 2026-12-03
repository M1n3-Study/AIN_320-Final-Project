@echo off
REM ============================================================
REM  Smart Image Organizer (imgsort) - Windows setup
REM  Run from the project folder:   setup.bat
REM  Optional:                       setup.bat cpu   (force CPU-only PyTorch)
REM ============================================================
setlocal EnableExtensions
cd /d "%~dp0"

echo.
echo === Smart Image Organizer setup ===
echo.

REM ---- 1. Find Python 3.10+ -----------------------------------
set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY (
    where python >nul 2>nul && set "PY=python"
)
if not defined PY (
    echo [ERROR] Python was not found. Install Python 3.10 or newer from https://www.python.org
    echo         and tick "Add python.exe to PATH" during installation.
    goto :fail
)
%PY% -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)"
if errorlevel 1 (
    echo [ERROR] Python 3.10 or newer is required. Found:
    %PY% --version
    goto :fail
)
for /f "delims=" %%v in ('%PY% --version') do echo [OK] %%v

REM ---- 2. Virtual environment ----------------------------------
if exist ".venv\Scripts\python.exe" (
    echo [OK] Virtual environment .venv already exists
) else (
    echo Creating virtual environment .venv ...
    %PY% -m venv .venv
    if errorlevel 1 goto :fail
)
set "VPY=.venv\Scripts\python.exe"
"%VPY%" -m pip install --upgrade pip
if errorlevel 1 goto :fail

REM ---- 3. PyTorch (CUDA build first, CPU fallback) -------------
set "TORCH_INDEX=https://download.pytorch.org/whl/cu126"
set "TORCH_KIND=CUDA 12.6"
if /i "%~1"=="cpu" (
    set "TORCH_INDEX=https://download.pytorch.org/whl/cpu"
    set "TORCH_KIND=CPU only (requested)"
) else (
    where nvidia-smi >nul 2>nul
    if errorlevel 1 (
        set "TORCH_INDEX=https://download.pytorch.org/whl/cpu"
        set "TORCH_KIND=CPU only (no NVIDIA driver found)"
    )
)
echo.
echo Installing PyTorch: %TORCH_KIND% ...
"%VPY%" -m pip install torch torchvision --index-url %TORCH_INDEX%
if errorlevel 1 goto :fail

echo.
"%VPY%" -c "import torch; print('[OK] torch', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'training and sorting will use the CPU (slower)')"
if errorlevel 1 goto :fail

REM ---- 4. The app and development tools ------------------------
echo.
echo Installing imgsort and development tools ...
"%VPY%" -m pip install -e ".[dev]"
if errorlevel 1 goto :fail

REM ---- 5. Settings file (never overwritten) --------------------
if exist "config\config.yaml" (
    echo [OK] config\config.yaml already exists - left unchanged
) else (
    copy "config\config.example.yaml" "config\config.yaml" >nul
    if errorlevel 1 goto :fail
    echo [OK] Created config\config.yaml from the example
)

REM ---- 6. Strip notebook outputs on commit (git repos only) ----
if exist ".git" (
    ".venv\Scripts\nbstripout.exe" --install
    if errorlevel 1 (
        echo [WARN] nbstripout could not be installed as a git filter - continuing
    ) else (
        echo [OK] nbstripout installed for this repository
    )
)

REM ---- 7. Quick check ------------------------------------------
echo.
".venv\Scripts\imgsort.exe" --help >nul
if errorlevel 1 goto :fail
echo [OK] imgsort is installed

echo.
echo === Setup complete ===
echo.
echo Next steps:
echo   .venv\Scripts\activate
echo   imgsort status
echo   imgsort index
echo   imgsort scan --dry-run
echo.
echo Tip: if data loading errors appear during training on Windows,
echo      set training.num_workers: 0 in config\config.yaml
echo.
endlocal
exit /b 0

:fail
echo.
echo === Setup FAILED - see the message above ===
endlocal
exit /b 1
