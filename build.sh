#!/usr/bin/env bash
# Builds native CUDA library + F# managed layer and runs the app.
# Usage: ./build.sh [--test | --bench]
set -euo pipefail
cd "$(dirname "$0")"

export DOTNET_CLI_TELEMETRY_OPTOUT=1 DOTNET_NOLOGO=1

command -v cmake >/dev/null 2>&1 || { echo "error: cmake >= 3.24 not found" >&2; exit 1; }
command -v nvcc >/dev/null 2>&1 || { echo "error: CUDA toolkit (nvcc) not found" >&2; exit 1; }
if ! command -v dotnet >/dev/null 2>&1; then
  if [ -x "${HOME}/.dotnet/dotnet" ]; then
    export PATH="${HOME}/.dotnet:${PATH}"
  else
    echo "error: .NET 8 SDK (dotnet) not found in PATH or ~/.dotnet" >&2; exit 1
  fi
fi

echo "=== [1/3] native CUDA library ==="
cmake -S native -B native/build -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build native/build --parallel

echo "=== [2/3] managed F# layer ==="
dotnet build managed/TropicalFabric.fsproj -c Release --nologo -v quiet

echo "=== [3/3] run ==="
exec dotnet managed/bin/Release/net8.0/TropicalFabric.dll "$@"
