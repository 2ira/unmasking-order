#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${ENV_NAME:-dllm_exp}"
CUDA_INDEX_URL="${CUDA_INDEX_URL:-https://download.pytorch.org/whl/cu124}"
DLLM_DIR="${DLLM_DIR:-dllm}"

if command -v conda >/dev/null 2>&1; then
  conda create -n "${ENV_NAME}" python=3.10 -y
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "${ENV_NAME}"
else
  echo "conda not found; create/activate a Python 3.10 environment manually before running this script." >&2
fi

pip install torch==2.5.1 --index-url "${CUDA_INDEX_URL}"

if [ ! -d "${DLLM_DIR}" ]; then
  git clone https://github.com/ZHZisZZ/dllm.git "${DLLM_DIR}"
fi

pushd "${DLLM_DIR}"
pip install -e .
git submodule update --init --recursive
if [ -d lm-evaluation-harness ]; then
  pushd lm-evaluation-harness
  pip install -e .
  popd
fi
popd

pip install -r requirements.txt
pip install -e .

python - <<'PY'
from transformers import AutoModel, AutoTokenizer

AutoTokenizer.from_pretrained("GSAI-ML/LLaDA-8B-Instruct", trust_remote_code=True)
AutoModel.from_pretrained("GSAI-ML/LLaDA-8B-Instruct", trust_remote_code=True)
AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
print("Tokenizer/model metadata downloaded. Full weights may still be lazily fetched by HF cache.")
PY
