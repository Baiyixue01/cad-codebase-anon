#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."
python -m stage2_code_decoder.evaluate
python -m stage2_code_decoder.compare_experiments
cat stage2_code_decoder/outputs/compare_stage2_experiments.csv

