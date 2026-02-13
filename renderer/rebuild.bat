@echo off
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
cd /d c:\Dev\VIZ-INR\renderer\build
echo === STARTING BUILD ===
cmake --build . --config Release --target viewer -j 2>&1
echo === BUILD EXIT CODE: %ERRORLEVEL% ===
