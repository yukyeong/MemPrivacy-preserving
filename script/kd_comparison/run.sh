#!/usr/bin/env bash
# Use this script from the existing MemPrivacy-preserving checkout.
set -euo pipefail
usage() { printf 'Usage: bash script/kd_comparison/run.sh {compute|archive|check|publish}\n' ; }
case "${1:-}" in
  ""|-h|--help) usage; exit 0 ;;
  compute|archive|check|publish) ;;
  *) usage >&2; exit 2 ;;
esac
if (( $# != 1 )); then usage >&2; exit 2; fi
export PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1
export MODEL_PYTHON="${MODEL_PYTHON:-python3}"
report_python="${REPORT_PYTHON:-python3}"
cd "$(dirname "$0")/../.."
s=script/kd_comparison
o=experiments/kd_comparison
py="$MODEL_PYTHON"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p "$o"
case "$1" in
  compute)
    "$py" -u "$s/features.py"
    "$py" "$s/check_inputs.py"
    "$py" "$s/provenance.py"
    "$py" -u "$s/transfer.py"
    "$py" -u "$s/aggregate.py"
    "$py" -u "$s/replay.py"
    ;;
  archive)
    "$py" -u "$s/archive.py"
    ;;
  publish)
    assets_dir="${MEMP_ASSETS_DIR:-local_inputs}"
    mkdir -p "$o/Origin/template"
    for name in SafetyScore_18.csv SafetyScore_18.opju; do
        if [[ ! -f "$o/Origin/template/$name" ]]; then
            cp "$assets_dir/$name" "$o/Origin/template/$name"
        fi
    done
    "$report_python" "$s/literature.py"
    "$report_python" "$s/excel.py"
    "$report_python" "$s/report.py"
    libreoffice -env:UserInstallation="file://$(mktemp -d /tmp/kdcomparison.XXXXXX)" --headless --convert-to pdf --outdir "$o" "$o/KD_report.docx"
    "$report_python" "$s/figures.py"
    cp "$s/Build_Origin.py" "$o/Origin/"
    "$report_python" "$s/Build_Origin.py" --verify
    "$report_python" "$s/package.py"
    ;;
  check)
    "$py" -u "$s/aggregate.py"
    "$py" -u "$s/replay.py"
    ;;
  *) echo 'Use compute, archive, check or publish.' >&2; exit 2 ;;
esac
