@echo off
setlocal EnableExtensions
title Food Recognition - Setup

REM ==================================================================
REM Settings
REM ==================================================================
set "SELF=%~f0"
set "PROJECT_DIR=%~dp0"
set "PYTHON_EXE="
set "GPU_PROBLEMS=0"
set "GPU_STATE=OK_ARCH"
set "GPU_VERIFIED=NO"
REM TF_MODE: STD = tensorflow 2.10.1 (CUDA if available) | DML = TensorFlow + DirectML plugin
set "TF_MODE=STD"

REM ---- Python 3.10 (3.10.11 = last 3.10 release with a Windows installer)
set "PY_VERSION=3.10.11"
set "PY_URL=https://www.python.org/ftp/python/%PY_VERSION%/python-%PY_VERSION%-amd64.exe"
set "PY_INSTALLER=%TEMP%\python-%PY_VERSION%-amd64.exe"
set "PY_DEFAULT=%LOCALAPPDATA%\Programs\Python\Python310\python.exe"

REM ---- CUDA 11.2 + cuDNN 8.1 (needed by TensorFlow 2.10.1 on GPUs up to RTX 40)
set "CUDA_DIR=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v11.2"
set "CUDA_URL=https://developer.download.nvidia.com/compute/cuda/11.2.2/local_installers/cuda_11.2.2_461.33_win10.exe"
set "CUDA_INSTALLER=%TEMP%\cuda_11.2.2_461.33_win10.exe"
set "CUDNN_URL=https://developer.download.nvidia.com/compute/redist/cudnn/v8.1.1/cudnn-11.2-windows-x64-v8.1.1.33.zip"
set "CUDNN_ZIP=%TEMP%\cudnn-11.2-windows-x64-v8.1.1.33.zip"
set "CUDNN_TMP=%TEMP%\cudnn_extract"

REM When started with this argument (elevated), only install CUDA/cuDNN.
if /i "%~1"=="--install-gpu-libs" goto :admin_gpu_install

echo ==========================================
echo       FOOD RECOGNITION - AUTO SETUP
echo ==========================================
echo.

REM ==================================================================
REM [1/7] GPU pre-checks
REM ==================================================================
echo [1/7] Checking GPU requirements...
call :check_gpu

if "%GPU_STATE%"=="NONE" goto :gpu_state_none
if "%GPU_STATE%"=="BLACKWELL" goto :gpu_state_blackwell
if "%GPU_PROBLEMS%"=="0" goto :gpu_prereqs_ok

REM ---- Supported GPU, but CUDA 11.2 and/or cuDNN 8.1 missing -------
echo.
echo       TensorFlow 2.10.1 needs CUDA 11.2 and cuDNN 8.1 for your GPU.
echo       They can be installed automatically:
echo         - CUDA 11.2.2 runtime libraries ^(about 3 GB download^)
echo         - cuDNN 8.1.1 ^(about 660 MB download^)
echo       Your NVIDIA driver is NOT changed. Administrator permission is
echo       required ^(a Windows prompt will appear^).
echo.
choice /c YN /n /m "Download and install them now? [Y/N]: "
if errorlevel 2 goto :gpu_manual_guide

call :run_admin_install
echo.
echo       Re-checking GPU requirements...
call :check_gpu
if "%GPU_PROBLEMS%"=="0" goto :gpu_prereqs_ok
echo       Some requirements are still missing after the automatic install.
goto :gpu_manual_guide

:gpu_manual_guide
echo.
echo       ------------------------------------------------------------
echo       Manual fix guide:
echo         - NVIDIA driver : https://www.nvidia.com/Download/index.aspx
echo         - CUDA 11.2     : https://developer.nvidia.com/cuda-11.2.0-download-archive
echo         - cuDNN 8.1     : https://developer.nvidia.com/rdp/cudnn-archive
echo           ^(copy its bin, include and lib contents into the CUDA v11.2 folder^)
echo         - Then restart the PC and run this file again.
echo       Without them TensorFlow will run on the CPU only ^(much slower^).
echo       Tip: Google Colab gives a free GPU.
echo       ------------------------------------------------------------
echo.
echo       Alternative: run TensorFlow on the GPU through DirectML ^(no CUDA needed^).
goto :offer_directml

:gpu_state_none
echo.
echo       No NVIDIA GPU / driver was detected.
echo       If this PC has an AMD or Intel GPU, TensorFlow can use it through
echo       DirectML. Otherwise it will run on the CPU.
echo.
goto :offer_directml

:gpu_state_blackwell
echo.
echo       ------------------------------------------------------------
echo       Your GPU is an RTX 50-series ^(Blackwell^) card.
echo       TensorFlow 2.10.1 + CUDA 11.2 cannot use it, and TensorFlow has
echo       no official CUDA GPU support on native Windows after 2.10.
echo.
echo       Option: TensorFlow 2.10 + the DirectML plugin. It runs on the GPU
echo       through DirectX 12 ^(no CUDA needed^), on native Windows.
echo         + same Python 3.10 / TensorFlow 2.10 code and notebooks
echo         - discontinued by Microsoft, slower than CUDA, and some
echo           operations may fall back to the CPU
echo         - not tested by us on RTX 50-series cards
echo       ------------------------------------------------------------
echo.
goto :offer_directml

:offer_directml
choice /c YN /n /m "Run TensorFlow on the GPU through DirectML? [Y/N]: "
if errorlevel 2 goto :dml_declined
set "TF_MODE=DML"
goto :gpu_check_done

:dml_declined
if "%GPU_STATE%"=="BLACKWELL" goto :gpu_check_done
goto :ask_continue_cpu

:ask_continue_cpu
choice /c YN /n /m "Continue the setup anyway (CPU only)? [Y/N]: "
if errorlevel 2 goto :cancelled
goto :gpu_check_done

:gpu_prereqs_ok
echo       All GPU requirements look good.

:gpu_check_done

REM ==================================================================
REM [2/7] Python 3.10 (64-bit): check, and install if missing
REM ==================================================================
echo.
echo [2/7] Checking for Python 3.10 ^(64-bit^)...
call :find_python

if defined PYTHON_EXE goto :python_found

echo       Python 3.10 was not found on this PC.
call :install_python
if not defined PYTHON_EXE goto :python_failed

:python_found
echo       Using: %PYTHON_EXE%
"%PYTHON_EXE%" --version
if errorlevel 1 goto :python_failed

cd /d "%PROJECT_DIR%"
if errorlevel 1 (
    echo ERROR: Could not open the project folder.
    pause
    exit /b 1
)

set "VENV_PY=%PROJECT_DIR%venv\Scripts\python.exe"

REM ==================================================================
REM [3/7] Virtual environment
REM ==================================================================
echo.
if not exist "%VENV_PY%" goto :venv_create
"%VENV_PY%" -c "import sys" >nul 2>&1
if not errorlevel 1 goto :venv_exists
echo [3/7] The existing venv is broken ^(it was probably created on another PC^).
echo       Deleting it and creating a new one...
rmdir /s /q "%PROJECT_DIR%venv"
if exist "%PROJECT_DIR%venv" (
    echo ERROR: Could not delete the old venv folder.
    echo Close VS Code / Jupyter / any running Python, then run this file again.
    pause
    exit /b 1
)
goto :venv_make
:venv_create
echo [3/7] Creating virtual environment...
:venv_make
"%PYTHON_EXE%" -m venv "%PROJECT_DIR%venv"
if errorlevel 1 (
    echo ERROR: Failed to create the virtual environment.
    pause
    exit /b 1
)
goto :venv_done
:venv_exists
echo [3/7] Existing virtual environment found.
:venv_done

REM ==================================================================
REM [4/7] pip
REM ==================================================================
echo.
echo [4/7] Upgrading pip...
"%VENV_PY%" -m pip install --upgrade pip
if errorlevel 1 (
    echo ERROR: pip upgrade failed.
    pause
    exit /b 1
)

REM ==================================================================
REM [5/7] Project packages
REM ==================================================================
echo.
echo [5/7] Installing project packages...
if "%TF_MODE%"=="DML" goto :install_dml

REM Standard TensorFlow 2.10.1 (uses CUDA when CUDA 11.2 + cuDNN 8.1 are present)
"%VENV_PY%" -m pip uninstall -y tensorflow-cpu tensorflow-directml-plugin >nul 2>&1
"%VENV_PY%" -m pip install "tensorflow==2.10.1" "numpy==1.23.5" pandas matplotlib scikit-learn "opencv-python==4.10.0.84" Pillow ipykernel
if errorlevel 1 goto :packages_failed
goto :packages_done

:install_dml
REM TensorFlow 2.10 CPU build + DirectML plugin (GPU through DirectX 12)
echo       Mode: TensorFlow 2.10 + DirectML plugin
"%VENV_PY%" -m pip uninstall -y tensorflow tensorflow-gpu >nul 2>&1
"%VENV_PY%" -m pip install "tensorflow-cpu==2.10.0" "tensorflow-directml-plugin==0.4.0.dev230202" "numpy==1.23.5" pandas matplotlib scikit-learn "opencv-python==4.10.0.84" Pillow ipykernel
if errorlevel 1 goto :packages_failed
goto :packages_done

:packages_failed
echo ERROR: Package installation failed.
pause
exit /b 1

:packages_done

REM ==================================================================
REM [6/7] Jupyter kernel + VS Code settings
REM ==================================================================
echo.
echo [6/7] Registering Jupyter kernel and VS Code settings...
"%VENV_PY%" -m ipykernel install --user --name food-recognition --display-name "Python 3.10 - Food Recognition"
if errorlevel 1 (
    echo ERROR: Could not register the Jupyter kernel.
    pause
    exit /b 1
)

if exist "%PROJECT_DIR%.vscode\settings.json" goto :vscode_exists
if not exist "%PROJECT_DIR%.vscode" mkdir "%PROJECT_DIR%.vscode"
(
    echo {
    echo     "python.defaultInterpreterPath": "${workspaceFolder}\\venv\\Scripts\\python.exe"
    echo }
) > "%PROJECT_DIR%.vscode\settings.json"
goto :vscode_done
:vscode_exists
echo       .vscode\settings.json already exists - left unchanged.
echo       Make sure the interpreter points to: venv\Scripts\python.exe
:vscode_done

REM ==================================================================
REM [7/7] Verify GPU access
REM ==================================================================
echo.
echo [7/7] Verifying TensorFlow GPU access ^(this can take a few seconds^)...
set "TF_CPP_MIN_LOG_LEVEL=1"
"%VENV_PY%" -c "import tensorflow as tf; g=tf.config.list_physical_devices('GPU'); print('      TensorFlow', tf.__version__, '- GPU devices:', g); x=tf.random.normal((256,256)); print('      Test matmul OK, sum =', float(tf.reduce_sum(tf.matmul(x,x)))); raise SystemExit(0 if g else 3)"
if not errorlevel 1 set "GPU_VERIFIED=YES"

echo ==========================================
echo SETUP COMPLETED SUCCESSFULLY
echo ==========================================
echo Interpreter: %VENV_PY%
echo Kernel: Python 3.10 - Food Recognition
echo.
if "%GPU_VERIFIED%"=="YES" goto :summary_tf_yes
echo TensorFlow GPU : NOT available - TensorFlow runs on the CPU.
echo                  Read the warnings printed above to see what is missing.
goto :summary_done
:summary_tf_yes
if "%TF_MODE%"=="DML" (
    echo TensorFlow GPU : detected through DirectML - training will use the GPU.
) else (
    echo TensorFlow GPU : detected through CUDA - training will use the GPU.
)
echo                  Tip: watch the GPU in Task Manager ^(Performance, GPU^) while training.
:summary_done
echo.
echo If you just installed CUDA or cuDNN, restart VS Code ^(or the PC^) so every
echo program sees the updated PATH.
echo.
pause
exit /b 0


REM ==================================================================
REM Cancelled by the user
REM ==================================================================
:cancelled
echo Setup cancelled.
pause
exit /b 1


REM ==================================================================
REM Python could not be found or installed
REM ==================================================================
:python_failed
echo.
echo ERROR: Python 3.10 is not available and could not be installed.
echo.
echo Please install Python 3.10 ^(64-bit^) manually from:
echo   https://www.python.org/downloads/release/python-31011/
echo then run this file again.
pause
exit /b 1


REM ==================================================================
REM Subroutine: GPU pre-checks
REM Sets GPU_STATE:
REM   NONE      no NVIDIA driver / GPU
REM   BLACKWELL RTX 50-series (compute capability 10+): TF 2.10 can't use it
REM   OK_ARCH   GPU supported by TF 2.10 / CUDA 11.2
REM and, for OK_ARCH, GPU_PROBLEMS = number of missing CUDA 11.2 / cuDNN 8 items.
REM ==================================================================
:check_gpu
set "GPU_PROBLEMS=0"
set "GPU_STATE=OK_ARCH"
set "CC_MAJOR="

nvidia-smi >nul 2>&1
if errorlevel 1 goto :no_driver

for /f "delims=" %%G in ('nvidia-smi --query-gpu^=name^,driver_version^,memory.total --format^=csv^,noheader 2^>nul') do echo       NVIDIA GPU: %%G

for /f "tokens=1 delims=." %%M in ('nvidia-smi --query-gpu^=compute_cap --format^=csv^,noheader 2^>nul') do set "CC_MAJOR=%%M"
if not defined CC_MAJOR goto :cc_name_fallback
echo(%CC_MAJOR%| findstr /r "^[0-9][0-9]*$" >nul
if errorlevel 1 set "CC_MAJOR="
if defined CC_MAJOR goto :cc_have

:cc_name_fallback
nvidia-smi --query-gpu=name --format=csv,noheader 2>nul | findstr /r /i "RTX.50[0-9][0-9]" >nul
if not errorlevel 1 set "CC_MAJOR=12"

:cc_have
if not defined CC_MAJOR goto :check_cuda
if %CC_MAJOR% GEQ 10 set "GPU_STATE=BLACKWELL"
if "%GPU_STATE%"=="BLACKWELL" exit /b 0

:check_cuda
REM Make the CUDA 11.2 DLLs visible to this session if they are installed.
if exist "%CUDA_DIR%\bin\cudart64_110.dll" set "PATH=%CUDA_DIR%\bin;%PATH%"

where cudart64_110.dll >nul 2>&1
if not errorlevel 1 goto :cuda_ok
echo       [X] CUDA 11.2 runtime not found ^(cudart64_110.dll^).
set /a GPU_PROBLEMS+=1
goto :check_cudnn
:cuda_ok
echo       [OK] CUDA 11.2 runtime found.

:check_cudnn
where cudnn64_8.dll >nul 2>&1
if not errorlevel 1 goto :cudnn_ok
echo       [X] cuDNN 8.1 not found ^(cudnn64_8.dll^).
set /a GPU_PROBLEMS+=1
goto :check_gpu_end
:cudnn_ok
echo       [OK] cuDNN 8 found.
goto :check_gpu_end

:no_driver
echo       [X] NVIDIA driver / GPU not detected ^(nvidia-smi failed^).
set "GPU_STATE=NONE"

:check_gpu_end
exit /b 0


REM ==================================================================
REM Subroutine: run the CUDA/cuDNN installer with Administrator rights
REM ==================================================================
:run_admin_install
net session >nul 2>&1
if not errorlevel 1 goto :already_admin
echo       Accept the Windows permission prompt. A second window will open
echo       and show the download and install progress. Please wait...
powershell -NoProfile -ExecutionPolicy Bypass -Command "Start-Process -FilePath '%SELF%' -ArgumentList '--install-gpu-libs' -Verb RunAs -Wait"
exit /b 0
:already_admin
call "%SELF%" --install-gpu-libs
exit /b 0


REM ==================================================================
REM Elevated task: install CUDA 11.2 runtime libraries + cuDNN 8.1.1
REM (the NVIDIA display driver is NOT installed or changed)
REM ==================================================================
:admin_gpu_install
title Food Recognition - Installing CUDA 11.2 and cuDNN 8.1
echo ==========================================
echo    CUDA 11.2 + cuDNN 8.1 INSTALLER
echo ==========================================
echo.
net session >nul 2>&1
if errorlevel 1 (
    echo ERROR: Administrator rights were not granted.
    pause
    exit /b 1
)

REM ---- CUDA 11.2 runtime libraries ----
if exist "%CUDA_DIR%\bin\cudart64_110.dll" goto :admin_cuda_done
echo [A] Downloading CUDA 11.2.2 ^(about 3 GB, this takes a while^)...
if exist "%CUDA_INSTALLER%" del /f /q "%CUDA_INSTALLER%" >nul 2>&1
curl.exe -L --fail -o "%CUDA_INSTALLER%" "%CUDA_URL%"
if not errorlevel 1 goto :admin_cuda_install
echo     curl failed. Trying BITS...
powershell -NoProfile -ExecutionPolicy Bypass -Command "Start-BitsTransfer -Source '%CUDA_URL%' -Destination '%CUDA_INSTALLER%'"
if errorlevel 1 goto :admin_fail_download

:admin_cuda_install
echo.
echo [B] Installing CUDA 11.2 runtime libraries ^(5-10 minutes, please wait^)...
start /wait "" "%CUDA_INSTALLER%" -s cudart_11.2 cublas_11.2 cublas_dev_11.2 cufft_11.2 cufft_dev_11.2 curand_11.2 curand_dev_11.2 cusolver_11.2 cusolver_dev_11.2 cusparse_11.2 cusparse_dev_11.2 cupti_11.2
del /f /q "%CUDA_INSTALLER%" >nul 2>&1
if not exist "%CUDA_DIR%\bin\cudart64_110.dll" goto :admin_fail_cuda
echo     CUDA 11.2 installed.
:admin_cuda_done

REM ---- cuDNN 8.1.1 ----
if exist "%CUDA_DIR%\bin\cudnn64_8.dll" goto :admin_cudnn_done
echo.
echo [C] Downloading cuDNN 8.1.1 ^(about 660 MB^)...
if exist "%CUDNN_ZIP%" del /f /q "%CUDNN_ZIP%" >nul 2>&1
curl.exe -L --fail -o "%CUDNN_ZIP%" "%CUDNN_URL%"
if not errorlevel 1 goto :admin_cudnn_extract
echo     curl failed. Trying BITS...
powershell -NoProfile -ExecutionPolicy Bypass -Command "Start-BitsTransfer -Source '%CUDNN_URL%' -Destination '%CUDNN_ZIP%'"
if errorlevel 1 goto :admin_fail_download

:admin_cudnn_extract
echo.
echo [D] Extracting cuDNN and copying it into the CUDA folder...
if exist "%CUDNN_TMP%" rmdir /s /q "%CUDNN_TMP%"
mkdir "%CUDNN_TMP%"
tar -xf "%CUDNN_ZIP%" -C "%CUDNN_TMP%"
if errorlevel 1 powershell -NoProfile -ExecutionPolicy Bypass -Command "Expand-Archive -LiteralPath '%CUDNN_ZIP%' -DestinationPath '%CUDNN_TMP%' -Force"

set "CUDNN_SRC=%CUDNN_TMP%\cuda"
if not exist "%CUDNN_SRC%\bin" set "CUDNN_SRC=%CUDNN_TMP%"
if not exist "%CUDNN_SRC%\bin\cudnn64_8.dll" goto :admin_fail_cudnn

xcopy "%CUDNN_SRC%\bin\*" "%CUDA_DIR%\bin\" /y /q /i >nul
xcopy "%CUDNN_SRC%\include\*" "%CUDA_DIR%\include\" /y /q /i >nul
xcopy "%CUDNN_SRC%\lib\x64\*" "%CUDA_DIR%\lib\x64\" /y /q /i >nul

del /f /q "%CUDNN_ZIP%" >nul 2>&1
rmdir /s /q "%CUDNN_TMP%" >nul 2>&1
if not exist "%CUDA_DIR%\bin\cudnn64_8.dll" goto :admin_fail_cudnn
echo     cuDNN installed.
:admin_cudnn_done

echo.
echo ==========================================
echo  DONE. You can close this window.
echo ==========================================
pause
exit /b 0

:admin_fail_download
echo.
echo ERROR: Download failed. Check your internet connection and try again.
pause
exit /b 1

:admin_fail_cuda
echo.
echo ERROR: The CUDA installer finished but cudart64_110.dll was not found in:
echo   %CUDA_DIR%\bin
echo Install CUDA 11.2 manually from:
echo   https://developer.nvidia.com/cuda-11.2.0-download-archive
pause
exit /b 1

:admin_fail_cudnn
echo.
echo ERROR: Could not install cuDNN automatically.
echo Download cuDNN 8.1 manually from https://developer.nvidia.com/rdp/cudnn-archive
echo and copy its bin, include and lib contents into:
echo   %CUDA_DIR%
pause
exit /b 1


REM ==================================================================
REM Subroutine: look for Python 3.10 64-bit
REM   1) Python launcher (py -3.10-64), which reads the Windows registry
REM   2) Standard per-user install folder
REM   3) Standard all-users install folder
REM ==================================================================
:find_python
set "PYTHON_EXE="

for /f "delims=" %%P in ('py -3.10-64 -c "import sys; print(sys.executable)" 2^>nul') do set "PYTHON_EXE=%%P"
if defined PYTHON_EXE exit /b 0

if exist "%PY_DEFAULT%" set "PYTHON_EXE=%PY_DEFAULT%"
if defined PYTHON_EXE exit /b 0

if exist "%ProgramFiles%\Python310\python.exe" set "PYTHON_EXE=%ProgramFiles%\Python310\python.exe"
exit /b 0


REM ==================================================================
REM Subroutine: download and silently install Python 3.10
REM   Per-user install: no admin rights needed, PATH is not modified.
REM ==================================================================
:install_python
echo       Downloading Python %PY_VERSION% ^(about 28 MB^)...
echo       %PY_URL%

if exist "%PY_INSTALLER%" del /f /q "%PY_INSTALLER%" >nul 2>&1

powershell -NoProfile -ExecutionPolicy Bypass -Command "$ProgressPreference='SilentlyContinue'; [Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -UseBasicParsing -Uri '%PY_URL%' -OutFile '%PY_INSTALLER%'"
if errorlevel 1 goto :download_fallback
if exist "%PY_INSTALLER%" goto :run_installer

:download_fallback
echo       PowerShell download failed. Trying curl...
curl.exe -L --fail -o "%PY_INSTALLER%" "%PY_URL%"
if errorlevel 1 goto :install_failed
if not exist "%PY_INSTALLER%" goto :install_failed

:run_installer
echo.
echo       Installing Python %PY_VERSION%. This can take a few minutes, please wait...
start /wait "" "%PY_INSTALLER%" /quiet InstallAllUsers=0 PrependPath=0 Include_launcher=0 Include_test=0 Include_doc=0 Shortcuts=0 AssociateFiles=0
del /f /q "%PY_INSTALLER%" >nul 2>&1

if not exist "%PY_DEFAULT%" goto :install_failed

set "PYTHON_EXE=%PY_DEFAULT%"
echo       Python %PY_VERSION% installed successfully.
exit /b 0

:install_failed
echo.
echo       ERROR: Automatic Python installation failed.
echo       Check your internet connection and try again.
if exist "%PY_INSTALLER%" del /f /q "%PY_INSTALLER%" >nul 2>&1
set "PYTHON_EXE="
exit /b 1