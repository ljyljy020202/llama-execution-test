#!/usr/bin/env bash
set -euo pipefail

/workspace/scripts/00_validate_data.sh
/workspace/scripts/01_pretest.sh
/workspace/scripts/02_finetune.sh
/workspace/scripts/03_posttest.sh

echo "All stages completed."
echo "- Pretest report : ${OUTPUT_DIR:-/outputs}/reports/pretest_report.json"
echo "- Posttest report: ${OUTPUT_DIR:-/outputs}/reports/posttest_report.json"
echo "- Adapter path   : ${OUTPUT_DIR:-/outputs}/checkpoints/adapter-final"
