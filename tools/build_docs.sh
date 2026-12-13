#!/usr/bin/env bash
# Build docs/main.pdf. Usage: tools/build_docs.sh [--checks]  (--checks re-runs ci checks first)
set -euo pipefail
cd "$(dirname "$0")/.."
[[ "${1:-}" == "--checks" ]] && python3 validation/run.py --ci
commit=$(python3 -c "import json,pathlib;p=pathlib.Path('docs/doc_state.json');print(json.loads(p.read_text()).get('documented_commit','none') if p.exists() else 'none')")
printf '\\renewcommand{\\DocCommit}{%s}\n\\renewcommand{\\DocDate}{%s}\n' "$commit" "$(date +%F)" > docs/generated/build_info.tex
cd docs && latexmk -pdf -interaction=nonstopmode -halt-on-error -quiet main.tex >/dev/null
echo "Built docs/main.pdf"
