#!/bin/bash
# Optional: publish web/ to surge.sh (GitHub Pages is the main host, see .github/workflows/pages.yml).
#   tools/build_surge.sh <domain>.surge.sh
set -euo pipefail
R="$(cd "$(dirname "$0")/.." && pwd)"
surge "$R/web" "${1:?usage: tools/build_surge.sh <name>.surge.sh}"
