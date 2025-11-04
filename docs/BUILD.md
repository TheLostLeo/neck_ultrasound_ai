# Build and Run Guide

This document walks you through setting up the environment, preparing datasets, training models, running inference, and launching the web apps.

## 1) Prerequisites
- OS: Linux or macOS (Windows WSL2 is fine)
- Python: 3.9–3.11 (project tested with 3.10)
- Optional: NVIDIA GPU with recent CUDA driver for faster training

System libs (optional for OpenCV headless issues):
- Debian/Ubuntu: `sudo apt-get update && sudo apt-get install -y libgl1 libglib2.0-0`

## 2) Create environment (pyenv + pyenv-virtualenv)
Use pyenv to manage Python versions and an isolated virtualenv (zsh shell).

Install pyenv prerequisites (Ubuntu/Debian example):
```bash
sudo apt-get update
sudo apt-get install -y build-essential libssl-dev zlib1g-dev \
  libbz2-dev libreadline-dev libsqlite3-dev curl llvm libncursesw5-dev \
  xz-utils tk-dev libxml2-dev libxmlsec1-dev libffi-dev liblzma-dev
```

Install pyenv and pyenv-virtualenv:
```bash
curl https://pyenv.run | bash
```

Add to ~/.zshrc and reload shell:
```bash
echo 'export PYENV_ROOT="$HOME/.pyenv"' >> ~/.zshrc
echo 'command -v pyenv >/dev/null || export PATH="$PYENV_ROOT/bin:$PATH"' >> ~/.zshrc
echo 'eval "$(pyenv init - zsh)"' >> ~/.zshrc
echo 'eval "$(pyenv virtualenv-init -)"' >> ~/.zshrc
exec $SHELL -l
```

Install and select Python:
```bash
pyenv install 3.10.13
pyenv local 3.10.13   # creates/uses .python-version in this repo
pyenv virtualenv 3.10.13 neck-ultrasound-ai
pyenv local neck-ultrasound-ai
python -m pip install --upgrade pip
pip install -r requirements.txt
```

GPU users: install a CUDA-enabled PyTorch instead of the CPU wheel in `requirements.txt` (adjust to your CUDA):
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

## 3) Project layout
Key folders:
- `data/` – raw datasets (see below)
- `models/` – model definitions
- `training/` – training entrypoints and utilities
- `inference/` – inference pipelines
- `webapp/` – FastAPI backend and Streamlit UI
- `outputs/` – generated outputs (create if missing)

Create `outputs/` if it doesn't exist:
```bash
mkdir -p outputs
```

## 4) Datasets
Prepare the datasets in the following locations:

1) Carotid Artery Segmentation (Momot)
- Source: https://data.mendeley.com/datasets/d4xt63mgjm/1
- Place images + masks under:
```
data/carotid_segmentation/images/
data/carotid_segmentation/masks/
```

2) Carotid Plaque Ultrasound (Kaggle)
- Source: https://www.kaggle.com/datasets/orvile/carotid-ultrasound-images
- Place images under:
```
data/carotid_plaque/images/
```
- Place tabular metadata (CSV) under:
```
data/carotid_plaque/metadata.csv
```

3) (Optional) Additional datasets for experimentation can be placed under `data/`.

## 5) Configuration
Edit `config.yaml` to reflect your paths and training hyperparameters. Example:
```yaml
paths:
  data_dir: ./data
  models_dir: ./models
  outputs_dir: ./outputs

training:
  batch_size: 8
  epochs: 50
  learning_rate: 0.0001

thresholds:
  plaque_risk_high: 0.75
  plaque_risk_moderate: 0.5
```

## 6) Train models
These training entrypoints are provided as stubs to be extended. Replace stubs with real loaders/loops or integrate your framework of choice.

- U-Net (carotid segmentation)
```bash
python training/train_segmentation.py --epochs 50
```

- Fusion CNN + MLP (plaque risk)
```bash
python training/train_plaque_fusion.py --epochs 50
```

- Custom CNN (optional baseline)
(Implement training similarly or reuse one of the above scripts.)

Save model checkpoints under `outputs/checkpoints/` or a path of your choice.

## 7) Run inference
- Unified pipeline
```bash
python -c "from inference.inference_pipeline import run_inference; print(run_inference('path/to/image.png', None, {}))"
```

- Custom CNN only
```bash
python -c "from inference.inference_custom_cnn import run_custom_cnn; print(run_custom_cnn('path/to/image.png', {}))"
```

- Comparison (multimodal vs custom CNN)
```bash
python -c "from inference.inference_compare import compare_models; print(compare_models('path/to/image.png', {}))"
```

## 8) Web applications
- Start FastAPI backend
```bash
uvicorn webapp.app_fastapi:app --reload --host 0.0.0.0 --port 8000
```
Open http://127.0.0.1:8000

- Start Streamlit UI
```bash
streamlit run webapp/app_streamlit.py
```

## 9) Docker
Build and run the FastAPI service:
```bash
docker build -t neck-ultrasound-ai .
docker run -p 8000:8000 neck-ultrasound-ai
```

## 10) Troubleshooting
- Missing imports like `torch`, `torchvision`, `fastapi`, `streamlit`: ensure the venv is active and `pip install -r requirements.txt` completed without errors.
- OpenCV headless error: install `libgl1` and `libglib2.0-0` via apt.
- GPU not detected: install a CUDA PyTorch wheel matching your driver; verify with `python -c "import torch; print(torch.cuda.is_available())"`.

## 11) Next steps
- Replace stubs with full data loaders, losses, metrics (Dice/IoU, AUC, etc.).
- Add proper checkpoint loading inside inference pipelines.
- Wire FastAPI `/predict` to call your inference functions and return JSON + image artifacts.
- Add unit tests and CI.
