#!/usr/bin/env bash
set -euo pipefail
usage() { printf 'Usage: bash script/inverted_mia_audit/run.sh {project|scores|verify|plots|publish}\n' ; }
case "${1:-}" in
  ""|-h|--help) usage; exit 0 ;;
  project|scores|verify|plots|publish) ;;
  *) usage >&2; exit 2 ;;
esac
if (( $# != 1 )); then usage >&2; exit 2; fi
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export MODEL_PYTHON="${MODEL_PYTHON:-python3}"
report_python="${REPORT_PYTHON:-python3}"
cd "$(dirname "$0")/../.."
s=script/inverted_mia_audit
o=experiments/inverted_mia_audit
py="$MODEL_PYTHON"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
case "$1" in
  scores) "$py" -u "$s/audit.py" ;;
  project)
    "$py" "$s/history.py" --pdf "${PAPER_PDF:-${MEMP_ASSETS_DIR:-local_inputs}/12.13论文手稿.pdf}"
    "$py" "$s/prepare.py"
    "$py" -u "$s/audit.py"
    "$py" "$s/c2st.py"
    "$py" "$s/verify_scores.py"
    ;;
  plots) "$py" "$s/plots.py" ;;
  verify) "$py" "$s/verify_scores.py"; "$py" "$s/plots.py" --check-only ;;
  publish)
    for template in Response_EN.md Manuscript_changes_EN.md inversion_section.tex; do
        file="${MEMP_ASSETS_DIR:-local_inputs}/inverted_mia_audit/$template"
        if [[ ! -f "$file" ]]; then
            echo "The optional publication stage requires a local template at $file" >&2
            exit 1
        fi
    done

    "$report_python" "$s/workbook.py"
    "$report_python" "$s/report.py"
    libreoffice -env:UserInstallation=file://"$(mktemp -d /tmp/mia_inv.XXXXXX)" --headless --convert-to pdf --outdir "$o" "$o/Inverted_MIA_Tables.docx" "$o/Response_EN.docx" "$o/Manuscript_changes_EN.docx"
    "$report_python" "$s/package.py"
    ;;
  *) echo 'Use scores, project, plots, verify or publish.' >&2; exit 2 ;;
esac
