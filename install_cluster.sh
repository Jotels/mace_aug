module load Python/3.11.3-GCCcore-12.3.0 CUDA/12.1.1 cuDNN/8.9.2.26-CUDA-12.1.1 cuTENSOR/1.7.0.1-CUDA-12.1.1
python -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install uv
uv pip install -r requirements.txt
