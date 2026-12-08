#!/bin/bash
set -e
OUTPUT_DIR=${1:?"Usage: ./train.sh <output_dir>"}
echo "Starting Q2 Training..."
python train.py "$OUTPUT_DIR"
echo "Q2 Training completed. Model saved to $OUTPUT_DIR"
