#!/bin/sh
set -eu
mkdir -p build
cp main.bbl build/main.bbl
for pass in 1 2 3; do
    pdflatex -no-shell-escape -halt-on-error -interaction=batchmode -output-directory=build main.tex
done
if grep -E 'undefined references|Citation .* undefined|Reference .* undefined' build/main.log; then
    exit 1
fi
test -s build/main.pdf
"${PYTHON:-python3}" scripts/pdf_metadata.py build/main.pdf
