from huggingface_hub import snapshot_download
Path_to_pretrained_FLUX_model="/mnt/gestalt/home/zhanzhongrui/models/ckpt_pretrained/FLUX.pth"
repo_id = "black-forest-labs/FLUX.1-dev"
snapshot_download(repo_id, local_dir=Path_to_pretrained_FLUX_model)
Path_to_pretrained_FLUX_adapter="/mnt/gestalt/home/zhanzhongrui/models/ckpt_pretrained/Adapter.pth"
repo_id = "alimama-creative/FLUX.1-dev-Controlnet-Inpainting-Alpha"
snapshot_download(repo_id, local_dir=Path_to_pretrained_FLUX_adapter)