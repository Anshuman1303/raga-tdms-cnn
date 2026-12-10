@echo off
rem CPU jobs, run one after the other: h1/h2 (2 threads), then the TDMS shift distances (4 threads).
rem Set PY to the Python interpreter to use (default: python on PATH). Logs go to ..\..\work\.
if "%PY%"=="" set PY=python
cd /d "%~dp0"
if not exist ..\..\work mkdir ..\..\work
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
set OPENBLAS_NUM_THREADS=2
"%PY%" run_cpu.py --threads 2 >> ..\..\work\driver_cpu.out 2>&1
set OMP_NUM_THREADS=4
set MKL_NUM_THREADS=4
set OPENBLAS_NUM_THREADS=4
"%PY%" c2_shift_tdms.py --dataset hmd >> ..\..\work\shift_tdms.out 2>&1
"%PY%" c2_shift_tdms.py --dataset cmd >> ..\..\work\shift_tdms.out 2>&1
