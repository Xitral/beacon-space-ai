#!/usr/bin/env bash
# Build an arXiv-ready source tarball from paper/ and figures/.
# Usage: tools/make_arxiv_bundle.sh [output.tar.gz]
# Rebuilds main.tex from main.md, compiles once to refresh main.bbl, copies only
# the figures the paper references, flattens \graphicspath, and test-compiles
# the bundle in a clean directory (pdflatex x2, no bibtex, as arXiv does with a .bbl).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="${1:-$ROOT/dist/beacon_arxiv_source.tar.gz}"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

cd "$ROOT"
python tools/md_to_tex.py
(cd paper && latexmk -pdf -interaction=nonstopmode -quiet main.tex >/dev/null)

mkdir -p "$WORK/src"
sed 's#\\graphicspath{{../figures/}}#\\graphicspath{{./}}#' paper/main.tex > "$WORK/src/main.tex"
cp paper/main.bbl paper/references.bib "$WORK/src/"
grep -o '\\includegraphics\(\[[^]]*\]\)\?{[^}]*}' paper/main.tex \
  | sed 's/.*{\(.*\)}/\1/' | sort -u | while read -r fig; do cp "figures/$fig" "$WORK/src/"; done

mkdir -p "$WORK/check" && cp "$WORK/src/"* "$WORK/check/"
(cd "$WORK/check" && pdflatex -interaction=nonstopmode main.tex >/dev/null && pdflatex -interaction=nonstopmode main.tex > log.txt)
if grep -E "undefined|Warning: Citation|File .* not found" "$WORK/check/main.log" | grep -v "Font"; then
  echo "bundle test compile has warnings above" >&2; exit 1
fi
mkdir -p "$(dirname "$OUT")"
tar -C "$WORK/src" -czf "$OUT" .
echo "wrote $OUT ($(tar -tzf "$OUT" | wc -l) files, $(du -h "$OUT" | cut -f1))"
grep -o "Output written on main.pdf ([0-9]* pages" "$WORK/check/main.log"
