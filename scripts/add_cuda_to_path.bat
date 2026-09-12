@echo off
REM 使用: add_cuda_to_path.bat [CUDA_ROOT]
REM 默认 CUDA_ROOT = C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8
setlocal
if "%~1"=="" (
  set "CUDA_ROOT=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8"
) else (
  set "CUDA_ROOT=%~1"
)

if not exist "%CUDA_ROOT%\bin" (
  echo 路径不存在: "%CUDA_ROOT%\bin"
  exit /b 1
)

set "PATH=%CUDA_ROOT%\bin;%PATH%"
echo 已将 %CUDA_ROOT%\bin 添加到 PATH（仅当前会话）
endlocal & set "PATH=%PATH%"

echo 要永久添加, 以管理员身份运行:
echo setx PATH "%%PATH%%;%CUDA_ROOT%\bin"
