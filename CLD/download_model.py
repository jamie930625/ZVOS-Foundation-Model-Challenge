import os, sys
from huggingface_hub import snapshot_download
dir_to_parent = sys.argv[1]
Path_to_pretrained_FLUX_model = os.path.join(dir_to_parent, "FLUX.pth")
repo_id = "black-forest-labs/FLUX.1-dev"
snapshot_download(repo_id, local_dir=Path_to_pretrained_FLUX_model)
Path_to_pretrained_FLUX_adapter = os.path.join(dir_to_parent, "Adapter.pth")
repo_id = "alimama-creative/FLUX.1-dev-Controlnet-Inpainting-Alpha"
snapshot_download(repo_id, local_dir=Path_to_pretrained_FLUX_adapter)