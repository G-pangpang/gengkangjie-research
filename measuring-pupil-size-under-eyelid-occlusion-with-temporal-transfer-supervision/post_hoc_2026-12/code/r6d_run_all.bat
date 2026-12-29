@echo off
set OMP_NUM_THREADS=4
set MKL_NUM_THREADS=4
set OPENBLAS_NUM_THREADS=4
set NUMEXPR_NUM_THREADS=4
set PY=<local path removed>
"%PY%" -I "%~dp0r6d_apure_analyse.py" align || exit /b 1
"%PY%" -I "%~dp0r6d_apure_analyse.py" analyse || exit /b 1
