#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<EOF
Usage: scripts/setup.sh [--yes] [--skip-models] [--test]

Sets up the project from scratch:
  1. checks Python 3.10+ and system packages
  2. creates .venv and installs requirements.txt
  3. creates .env from .env.example
  4. installs Ollama if missing, starts it and pulls the LLM
  5. downloads the CLIP and EasyOCR models
  6. downloads and generates the sample images

  --yes          answer yes to every question (e.g. installing Ollama)
  --skip-models  skip steps 4-5 (no large downloads)
  --test         run the test suite at the end
EOF
}

YES=0 SKIP_MODELS=0 RUN_TESTS=0
for arg in "$@"; do
  case "$arg" in
    -y|--yes) YES=1 ;;
    --skip-models) SKIP_MODELS=1 ;;
    --test) RUN_TESTS=1 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $arg"; usage; exit 1 ;;
  esac
done

cd "$(dirname "$0")/.."

step() { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
fail() { printf '\033[31mError:\033[0m %s\n' "$*" >&2; exit 1; }
ask() {
  [[ $YES == 1 ]] && return 0
  read -r -p "$1 [y/N] " reply
  [[ $reply =~ ^[Yy]$ ]]
}

step "Checking system requirements"
command -v python3 >/dev/null || fail "python3 not found. Install it with: sudo apt install python3"
python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' \
  || fail "Python 3.10+ is required, found $(python3 --version)"
python3 -c 'import venv, ensurepip' 2>/dev/null \
  || fail "the venv module is missing. Install it with: sudo apt install python3-venv"
if [[ ! -f /usr/share/fonts/truetype/dejavu/DejaVuSans.ttf ]]; then
  fail "DejaVu fonts are missing (needed for the synthetic samples). Install them with: sudo apt install fonts-dejavu-core"
fi
echo "$(python3 --version), venv and fonts OK"
if command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then
  echo "NVIDIA GPU found"
else
  echo "No NVIDIA GPU found, the models will run on the CPU (slower)"
fi

step "Creating the virtual environment and installing packages"
[[ -d .venv ]] || python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip --quiet
pip install -r requirements.txt

step "Creating .env"
if [[ -f .env ]]; then
  echo ".env already exists, left unchanged"
else
  cp .env.example .env
  echo "created .env from .env.example"
fi

BACKEND=$(python -c 'from pipeline.common import load_config; print(load_config()["extract"]["backend"])')
LLM_MODEL=$(python -c 'from pipeline.common import load_config; c = load_config()["extract"]; print(c[c["backend"]]["model"])')

if [[ $SKIP_MODELS == 1 ]]; then
  step "Skipping model downloads (--skip-models)"
elif [[ $BACKEND != ollama ]]; then
  step "LLM backend is '$BACKEND', skipping Ollama"
  grep -q '^LLM_API_KEY=.\+' .env || echo "Remember to set LLM_API_KEY in .env"
else
  step "Setting up Ollama and $LLM_MODEL"
  if ! command -v ollama >/dev/null; then
    if ask "Ollama is not installed. Install it now with the official script (needs sudo)?"; then
      curl -fsSL https://ollama.com/install.sh | sh
    else
      fail "Ollama is required for the default backend. Install it from https://ollama.com, or use the API backend (see docs/hasznalat.md)"
    fi
  fi
  if ! ollama list >/dev/null 2>&1; then
    echo "starting the Ollama server in the background"
    nohup ollama serve >/tmp/ollama.log 2>&1 &
    for _ in $(seq 30); do ollama list >/dev/null 2>&1 && break; sleep 1; done
    ollama list >/dev/null 2>&1 || fail "the Ollama server did not start, see /tmp/ollama.log"
  fi
  ollama pull "$LLM_MODEL"
fi

if [[ $SKIP_MODELS == 0 ]]; then
  step "Downloading the CLIP and EasyOCR models"
  python - <<'EOF'
from pipeline.common import load_config
from pipeline.classify import Classifier
from pipeline.ocr import OCR

cfg = load_config()
Classifier(cfg)
OCR(cfg)
print("models ready")
EOF
fi

step "Preparing the sample images"
python scripts/fetch_samples.py

if [[ $RUN_TESTS == 1 ]]; then
  step "Running the tests"
  python -m pytest -q
fi

step "Done"
cat <<EOF
Activate the environment in every new terminal:
  source .venv/bin/activate

Then for example:
  python -m pipeline.run data/samples/*.png     # full pipeline, results in outputs/
  streamlit run app.py                          # web UI at http://localhost:8501
EOF
