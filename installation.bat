@echo off
setlocal EnableExtensions DisableDelayedExpansion
title YELDA Super GUI - Installation et lancement
pushd "%~dp0" || exit /b 1
set "PYTHONHOME="
set "PYTHONPATH="
set "PY=.yelda-venv\Scripts\python.exe"
if not exist "requirements.txt" goto missing
if not exist "yelda_gui.py" goto missing
if not exist "gpu.py" goto missing
if exist "%PY%" goto check

echo Recherche de Python 64 bits avec Tk...
for %%V in (3.11 3.12 3.13 3.10) do (
    py -%%V -c "import tkinter,sys; sys.exit(sys.maxsize < 2**32)" >nul 2>&1
    if not errorlevel 1 (
        py -%%V -m venv .yelda-venv
        if errorlevel 1 goto failed
        goto check
    )
)
python -c "import tkinter,sys; sys.exit(sys.maxsize < 2**32 or not (3,10) <= sys.version_info[:2] <= (3,13))" >nul 2>&1
if errorlevel 1 goto python_missing
python -m venv .yelda-venv
if errorlevel 1 goto failed

:check
"%PY%" -c "import tkinter,sys; sys.exit(sys.maxsize < 2**32 or not (3,10) <= sys.version_info[:2] <= (3,13))"
if errorlevel 1 goto broken
echo Verification de PyTorch CUDA et des dependances...
"%PY%" -c "import torch, torchvision, spandrel, numpy, PIL, sys; sys.exit(not torch.version.cuda or tuple(map(int,torch.__version__.split('.')[:2])) < (2,6))" >nul 2>&1
if not errorlevel 1 goto gpu

echo Installation de PyTorch CUDA 12.6 - plusieurs Go a telecharger...
"%PY%" -m pip install --upgrade pip
if errorlevel 1 goto failed
"%PY%" -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.8.0+cu126 torchvision==0.23.0+cu126
if errorlevel 1 goto failed
"%PY%" -m pip install -r requirements.txt
if errorlevel 1 goto failed
"%PY%" -m pip check
if errorlevel 1 goto failed

:gpu
"%PY%" -c "import torch, torchvision, spandrel, numpy, PIL; from gpu import require_cuda; require_cuda(torch); x=torch.ones((16,16),device='cuda:0',dtype=torch.float16); print('Test CUDA FP16', (x @ x)[0,0].item())"
if errorlevel 1 goto cuda_failed
where ffmpeg.exe >nul 2>&1
if errorlevel 1 goto video_warning
where ffprobe.exe >nul 2>&1
if not errorlevel 1 goto launch
:video_warning
echo Video indisponible sans FFmpeg et ffprobe dans le PATH. Les images restent accessibles.
:launch
echo Lancement de YELDA...
"%PY%" yelda_gui.py
if errorlevel 1 goto failed
popd
exit /b 0

:missing
echo Placez installation.bat dans le dossier extrait contenant yelda_gui.py, gpu.py et requirements.txt.
goto failed
:broken
echo Environnement incompatible. Fermez YELDA et renommez le dossier .yelda-venv avant de relancer.
:python_missing
echo Installez Python 3.11 64 bits avec Tcl/Tk et le lanceur py depuis https://www.python.org/downloads/windows/
goto failed
:cuda_failed
echo Echec du test GPU. Consultez le message ci-dessus et verifiez le pilote NVIDIA.
echo Aucun basculement CPU.
:failed
echo YELDA interrompu. Consultez les erreurs ci-dessus.
popd
pause
exit /b 1
