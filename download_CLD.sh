#!/bin/bash
python download_model.py ./CLD/FLUX_ckpt
hf download thuteam/CLD --local-dir ./CLD/ckpt