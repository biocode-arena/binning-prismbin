#!/usr/bin/env bash
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$DIR/bin"

if g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -I"$DIR/src" "$DIR/src/main.cpp" -o "$DIR/bin/prismbin"; then
    exit 0
else
    g++ -O3 -fopenmp -std=c++20 -Wall -Wextra -I"$DIR/src" "$DIR/src/main.cpp" -o "$DIR/bin/prismbin"
fi
