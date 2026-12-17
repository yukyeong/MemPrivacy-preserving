#!/usr/bin/env bash
# Explicit stages keep score replay separate from optional CC3M downloads.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
export PROJECT_ROOT="${PROJECT_ROOT:-$(cd -- "$here/../.." && pwd -P)}"
PROJECT_ROOT="$(cd -- "$PROJECT_ROOT" && pwd -P)"
export MEMP_ASSETS_DIR="${MEMP_ASSETS_DIR:-$PROJECT_ROOT/local_inputs}"
if [[ $MEMP_ASSETS_DIR != /* ]]; then MEMP_ASSETS_DIR="$PROJECT_ROOT/$MEMP_ASSETS_DIR"; fi
export PAPER_PDF="${PAPER_PDF:-$MEMP_ASSETS_DIR/12.13论文手稿.pdf}"
if [[ $PAPER_PDF != /* ]]; then PAPER_PDF="$PROJECT_ROOT/$PAPER_PDF"; fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
py="${MODEL_PYTHON:-${PYTHON:-python3}}"
docpy="${REPORT_PYTHON:-$py}"
out="$PROJECT_ROOT/experiments/rn101_low_fpr"
usage() {
  cat <<'HELP'
Usage: bash script/rn101_low_fpr/run.sh STAGE [STAGE ...]
  smoke          synthetic CPU checks, no files or network required
  archive        compare original manuscript p. 11 against saved logs
  download       fetch public CC3M shards and official metadata (network)
  original-urls  retry missing public URLs from trusted CC3M lists (network)
  infer          score verified local shards with frozen checkpoints (CUDA)
  pool           deduplicate and select image sets from scored shards
  refit          retrain WSA classifiers only (CUDA)
  sensitivity    repeat with a uniform JPEG transform (CUDA)
  compute        infer, pool, refit, sensitivity and scores, offline
  scores         recompute ROC, bootstrap and calibration tables from arrays
  audit          check the reference uncertainty kit and export score CSV
  report         export table CSV, editable DOCX and XLSX, and draft reply
  pdf            render DOCX and append the tables to a manuscript copy
  verify         validate rendered outputs and build local ZIP bundles
  publish        run report, pdf and verify locally, with no upload
  image-index    optional SHA-256 index over flat ImageNet training JPEGs
See README.md for required inputs and environment variables.
HELP
}
require_files() {
  local f
  for f in "$@"; do
    [[ -f "$f" ]] || { printf 'Missing input: %s\n' "$f" >&2; return 1; }
  done
}
render_pdfs() (
  local tool profile file
  tool="${LIBREOFFICE:-libreoffice}"
  command -v "$tool" >/dev/null || { echo 'Install LibreOffice or set LIBREOFFICE.' >&2; exit 1; }
  require_files "$PAPER_PDF" "$out/archive/verification.json"
  profile="$(mktemp -d)"
  trap 'rmdir "$profile" 2>/dev/null || true' EXIT
  local docs=()
  for file in Tables_III_IV_two_files Tables_III_IV Supplement Calibration Reviewer_response_EN; do
    require_files "$out/$file.docx"
    docs+=("$out/$file.docx")
  done
  "$docpy" - "$tool" "$profile" "$out" "${docs[@]}" <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil, subprocess, sys
tool, parent, output, *inputs = sys.argv[1:]
with TemporaryDirectory(dir=parent) as work:
    profile = (Path(work).resolve() / "profile").as_uri()
    subprocess.run([tool, "-env:UserInstallation=" + profile, "--headless",
                    "--convert-to", "pdf", "--outdir", work, *inputs], check=True)
    for source in inputs:
        name = Path(source).with_suffix(".pdf").name
        pdf = Path(work) / name
        if not pdf.is_file() or not pdf.stat().st_size:
            raise RuntimeError(f"Failed to render {source}")
        shutil.copyfile(pdf, Path(output)/name)
PY
  "$docpy" "$here/annotate.py"
)
run_stage() {
  local item
  case "$1" in
    --help|-h|help) usage ;;
    smoke) "$py" "$here/smoke_test.py" ;;
    archive)
      require_files "$PAPER_PDF"
      "$py" "$here/archive.py" ;;
    download)
      require_files "$PROJECT_ROOT/datasets/cc3m_train.tsv" "$PROJECT_ROOT/datasets/cc3m_val.tsv" "$PROJECT_ROOT/datasets/cc3m_train.csv"
      for item in official recover extra; do "$py" "$here/$item.py"; done ;;
    original-urls)
      require_files "$out/extra.json" "$out/models.json" "$out/official_audit.json"
      "$py" "$here/missing.py" ;;
    infer)
      require_files "$out/shards.json" "$out/archive_inventory.json" "$out/extra.json" \
        "$PROJECT_ROOT/experiments/reviewer_revision/tableII_fig5/recheck/evaluate.py"
      "$py" "$here/infer.py" ;;
    pool|refit) "$py" "$here/$1.py" ;;
    sensitivity) "$py" "$here/encoding_check.py" ;;
    compute)
      for item in infer pool refit sensitivity scores; do run_stage "$item"; done ;;
    scores)
      require_files "$out/data/image_index.csv"
      "$py" "$here/stats.py" ;;
    audit)
      require_files "$out/data/empirical.csv" "$out/data/calibrated.csv" "$MEMP_ASSETS_DIR/CLIP_Low_FPR_Uncertainty_Kit.zip"
      "$py" "$here/audit_low.py" ;;
    report)
      require_files "$MEMP_ASSETS_DIR/rn101_low_fpr/Reviewer_response_EN.md"
      require_files "$out/data/summary.csv" "$out/archive/summary.csv" "$out/archive/manuscript.csv"
      for item in layout_low paper_low excel_low reply_low; do "$docpy" "$here/$item.py"; done ;;
    pdf) render_pdfs ;;
    verify)
      require_files "$out/verification.json" "$out/data/index_Two_files.json" "$out/official_audit.json"
      "$docpy" "$here/verify_low.py" ;;
    publish)
      for item in report pdf verify; do run_stage "$item"; done ;;
    image-index) "$py" "$here/hash_index.py" ;;
    *) printf 'Unknown stage: %s\n' "$1" >&2; usage >&2; return 2 ;;
  esac
}
if [[ $# -eq 0 ]]; then usage; exit 0; fi
for stage in "$@"; do run_stage "$stage"; done
