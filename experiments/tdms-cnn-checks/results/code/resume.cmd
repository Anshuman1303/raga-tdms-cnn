@echo off
rem Run (or re-run after a crash or restart) both checks: every step skips work that is already done.
rem Set PY to the Python interpreter to use (default: python on PATH). Logs go to ..\..\work\.
if "%PY%"=="" set PY=python
set OMP_NUM_THREADS=4
set MKL_NUM_THREADS=4
set OPENBLAS_NUM_THREADS=4
cd /d "%~dp0"
if not exist ..\..\work mkdir ..\..\work
start "checks-cpu" /b cmd /c call "%~dp0cpu_all.cmd"
"%PY%" run_gpu.py --phases c2 c2eval h3sel --inputs marg hist >> ..\..\work\driver_gpu.out 2>&1
"%PY%" c03_select.py >> ..\..\work\driver_gpu.out 2>&1
"%PY%" run_gpu.py --phases h3final --inputs marg hist >> ..\..\work\driver_gpu.out 2>&1
