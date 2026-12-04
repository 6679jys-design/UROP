@echo off
rem Build into cpp\build and run the tests. Needs VS 2022 Build Tools and ..\Valeo_Scala_C++_SDK
setlocal
set "VS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools"
set "CMAKE=%VS%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
call "%VS%\VC\Auxiliary\Build\vcvars64.bat" >nul 2>nul
"%CMAKE%" -S "%~dp0." -B "%~dp0build" -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Release || exit /b 1
"%CMAKE%" --build "%~dp0build" || exit /b 1
"%~dp0build\test_pipeline.exe" || exit /b 1
