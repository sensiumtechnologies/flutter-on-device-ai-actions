#!/usr/bin/env bash
# Step 4: shrink to 8-bit and convert to .litertlm
# The last two flags matter: they make the phone build prompts and read
# function calls the same way as in training.
# Usage: ./convert.sh my-model out
set -euo pipefail
litert-torch export_hf \
  --model="$1" \
  --output_dir="$2" \
  --quantization_recipe=dynamic_wi8_afp32 \
  --litert_lm_model_type_override=function_gemma \
  --use_jinja_template=True
ls -lh "$2"/*.litertlm
