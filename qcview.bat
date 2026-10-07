@echo off
rem Start qcview; drag an output or structure file onto this file to open it directly.
cd /d "%~dp0"
py -3 -m qcview %* || python -m qcview %*
pause
