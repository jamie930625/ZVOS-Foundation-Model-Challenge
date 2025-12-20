#!/bin/bash

# Check if token is provided
if [ -z "$1" ]; then
    echo "Error: No Hugging Face token provided."
    echo "Usage: bash download_CLD.sh <your_hf_token>"
    exit 1
fi

HF_TOKEN=$1

source $(conda info --base)/etc/profile.d/conda.sh
conda activate CLD

# Export the token so the Python script can see it
export HF_TOKEN=$HF_TOKEN

echo "Starting download..."
python ./CLD/download_model.py ./CLD/FLUX_ckpt
hf download thuteam/CLD --local-dir ./CLD/ckpt

conda deactivate
echo "Download complete."