#!/bin/bash

set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
PLAYGROUND_DIR=$(dirname "$SCRIPT_DIR")

CPT_MODEL_PATH=${CPT_MODEL_PATH:-"$PLAYGROUND_DIR/Latent_GenRec/models/cpt/unsloth"}
VALID_PARQUET=${VALID_PARQUET:-"$PLAYGROUND_DIR/Latent_GenRec/datasets/v5/val_sampled_5000_seed42.parquet"}
OUTPUT_DIR=${OUTPUT_DIR:-"$SCRIPT_DIR/.result"}
OUTPUT_JSON=${OUTPUT_JSON:-"$OUTPUT_DIR/lllm_beam_ckpt.json"}

NUM_SAMPLES=${NUM_SAMPLES:-5000}
NUM_BEAMS=${NUM_BEAMS:-10}
MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-3}
PROMPT_BATCH_SIZE=${PROMPT_BATCH_SIZE:-32}
MEMORY_RATIO=${MEMORY_RATIO:-0.8}
MAX_RUNNING_REQ=${MAX_RUNNING_REQ:-256}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-8192}
PROMPT_MAX_LENGTH=${PROMPT_MAX_LENGTH:-0}

mkdir -p "$OUTPUT_DIR"

python "$SCRIPT_DIR/beam_search_eval.py" \
    --model_path "$CPT_MODEL_PATH" \
    --eval_file "$VALID_PARQUET" \
    --num_samples "$NUM_SAMPLES" \
    --num_beams "$NUM_BEAMS" \
    --max_new_tokens "$MAX_NEW_TOKENS" \
    --prompt_batch_size "$PROMPT_BATCH_SIZE" \
    --memory_ratio "$MEMORY_RATIO" \
    --max_running_req "$MAX_RUNNING_REQ" \
    --max_model_len "$MAX_MODEL_LEN" \
    --prompt_max_length "$PROMPT_MAX_LENGTH" \
    --out_json "$OUTPUT_JSON"
