#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 5 ]; then
    echo "Usage: $0 <contigs.fna> <depth.tsv> <bams|-> <out.tsv> <threads>" >&2
    exit 1
fi

CONTIGS="$1"
DEPTH="$2"
BAMS="$3"
OUT="$4"
THREADS="$5"

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BIN="$DIR/bin/prismbin"

if [ ! -x "$BIN" ]; then
    "$DIR/build.sh" >&2
fi

mkdir -p "$(dirname "$OUT")"
export OMP_NUM_THREADS="$THREADS"
exec "$BIN" "$CONTIGS" "$DEPTH" "$BAMS" "$OUT" "$THREADS"
