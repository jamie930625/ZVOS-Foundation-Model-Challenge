#!/bin/bash
conda activate CLD
python ./CLD/download_model.py ./CLD/FLUX_ckpt
hf download thuteam/CLD --local-dir ./CLD/ckpt
conda deactivate