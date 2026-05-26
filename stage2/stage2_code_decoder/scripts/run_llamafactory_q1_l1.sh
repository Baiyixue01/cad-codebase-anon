#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

python -m stage2_code_decoder.train --experiment stage2_qwen25_coder_q1_no_embed --resume
python -m stage2_code_decoder.train --experiment stage2_llama31_8b_l1_no_embed --resume
