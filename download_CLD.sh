#!/bin/bash

# Ensure Conda commands are available
source $(conda info --base)/etc/profile.d/conda.sh
conda activate CLD

export HF_TOKEN=$1
 
python ./CLD/download_model.py ./CLD/FLUX_ckpt
hf download thuteam/CLD --local-dir ./CLD/ckpt
conda deactivate