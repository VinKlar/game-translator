@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Run start.bat first to create the environment.
  pause
  exit /b 1
)
echo Close the translator before continuing.
echo Installing CUDA-enabled PyTorch. This downloads several gigabytes.
.venv\Scripts\python.exe -m pip install --upgrade "torch==2.8.0" --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 goto error
.venv\Scripts\python.exe -m pip install --no-deps --force-reinstall onnxruntime-gpu==1.22.0
if errorlevel 1 goto error
.venv\Scripts\python.exe -c "import torch; print('PyTorch:', torch.__version__, 'CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'unavailable'); exit(0 if torch.cuda.is_available() else 1)"
if errorlevel 1 goto error
echo GPU setup completed.
pause
exit /b
:error
echo GPU setup failed. See details above.
pause
