param(
    [string]$CudaRoot = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v11.8"
)

$bin = Join-Path $CudaRoot "bin"

if (-not (Test-Path $bin)) {
    Write-Host "Path does not exist: $bin" -ForegroundColor Yellow
    exit 1
}

$env:PATH = "$bin;$env:PATH"
Write-Host "Added $bin to PATH (current session only)"

Write-Host "To add permanently to user PATH, run:"
Write-Host '[Environment]::SetEnvironmentVariable("Path", "' + $bin + ';" + [Environment]::GetEnvironmentVariable("Path","User"), "User")'
