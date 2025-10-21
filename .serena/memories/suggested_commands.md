# Suggested Commands
- Environment setup: `conda create -n deepseek-ocr python=3.12.9 -y`, `conda activate deepseek-ocr`, `pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu118`, `pip install vllm-0.8.5+cu118-cp38-abi3-manylinux1_x86_64.whl`, `pip install -r requirements.txt`, `pip install flash-attn==2.7.3 --no-build-isolation`.
- vLLM image inference: `cd DeepSeek-OCR-master/DeepSeek-OCR-vllm && python run_dpsk_ocr_image.py`.
- vLLM PDF inference: `cd DeepSeek-OCR-master/DeepSeek-OCR-vllm && python run_dpsk_ocr_pdf.py`.
- vLLM batch evaluation: `cd DeepSeek-OCR-master/DeepSeek-OCR-vllm && python run_dpsk_ocr_eval_batch.py`.
- Transformers entry point: `cd DeepSeek-OCR-master/DeepSeek-OCR-hf && python run_dpsk_ocr.py`.
- Common macOS CLI utilities: `ls` (list directory), `find . -name "pattern"`, `rg "needle"` (ripgrep search), `python -m venv venv` (optional alt env), `git status` / `git diff` for version control.