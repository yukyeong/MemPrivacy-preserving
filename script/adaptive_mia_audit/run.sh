#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
s=script/adaptive_mia_audit
o=experiments/adaptive_mia_audit
py=${MODEL_PYTHON:-/home/august/miniconda3/envs/MemPrivacy-preserving/bin/python}
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$o"
case "${1:-scores}" in
    compute)
        "$py" -u "$s/shadows.py"
        "$py" -u "$s/attacks.py"
        "$py" -u "$s/native_cache.py"
        "$py" -u "$s/native_probe.py"
        "$py" -u "$s/metrics.py"
        "$py" -u "$s/diagnostics.py"
        "$py" "$s/independent_check.py"
        ;;
    scores)
        "$py" "$s/metrics.py"
        "$py" "$s/roc_figure.py"
        ;;
    publish)
        python3 "$s/paper.py"
        python3 "$s/workbook.py"
        "$py" "$s/figures.py"
        "$py" "$s/roc_figure.py"
        libreoffice -env:UserInstallation=file://"$(mktemp -d /tmp/mia_ada.XXXXXX)" --headless --convert-to pdf --outdir "$o" "$o/Adaptive_MIA_Tables.docx" "$o/Reviewer_response_EN.docx"
        python3 "$s/release.py"
        ;;
    *) echo 'Use compute, scores or publish.' >&2; exit 2 ;;
esac
