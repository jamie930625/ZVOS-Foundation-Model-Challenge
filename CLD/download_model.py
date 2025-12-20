import os, sys
from huggingface_hub import snapshot_download

# Check for token
token = os.getenv("HF_TOKEN")
if not token:
    print("Warning: HF_TOKEN environment variable not found. Gated models may fail.")

dir_to_parent = sys.argv[1]

# Download FLUX.1-dev
print("Downloading FLUX.1-dev...")
repo_id = "black-forest-labs/FLUX.1-dev"
snapshot_download(
    repo_id=repo_id, 
    local_dir=os.path.join(dir_to_parent, "FLUX.pth"),
    token=token
)

# Download Controlnet Inpainting Alpha
print("Downloading Adapter...")
repo_id = "alimama-creative/FLUX.1-dev-Controlnet-Inpainting-Alpha"
snapshot_download(
    repo_id=repo_id, 
    local_dir=os.path.join(dir_to_parent, "Adapter.pth"),
    token=token
)