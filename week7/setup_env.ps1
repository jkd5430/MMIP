# One-time setup of the week7 conda environment (does not modify allen_liver).
$ErrorActionPreference = 'Stop'
conda create -n mmip_w7 python=3.10 -y
conda run -n mmip_w7 python -m pip install --upgrade pip
conda run -n mmip_w7 python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu118
conda run -n mmip_w7 python -m pip install -r (Join-Path $PSScriptRoot 'requirements.txt')
conda run -n mmip_w7 python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
