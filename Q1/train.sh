#!/bin/bash
set -e
OUTPUT_DIR=${1:?"Usage: ./train.sh <output_dir>"}
echo "Starting Q1 Training..."
python train.py "$OUTPUT_DIR"
echo "Q1 Training completed. Model saved to $OUTPUT_DIR"
