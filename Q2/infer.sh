#!/bin/bash
set -e
LANG=${1:?"Usage: ./infer.sh <lang> <test_file> <output_dir>"}
TEST_FILE=${2:?"Usage: ./infer.sh <lang> <test_file> <output_dir>"}
OUTPUT_DIR=${3:?"Usage: ./infer.sh <lang> <test_file> <output_dir>"}
echo "Starting Q2 Inference for language: $LANG"
python infer.py "$LANG" "$TEST_FILE" "$OUTPUT_DIR"
echo "Q2 Inference complete. Output: $OUTPUT_DIR/Q2_${LANG}.jsonl"
