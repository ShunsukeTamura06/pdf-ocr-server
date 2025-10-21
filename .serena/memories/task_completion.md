# Task Completion Checklist
- Run the relevant inference script (`python DeepSeek-OCR-master/DeepSeek-OCR-vllm/run_dpsk_ocr_image.py`, `run_dpsk_ocr_pdf.py`, or `run_dpsk_ocr_eval_batch.py`) or the transformers entry point (`python DeepSeek-OCR-master/DeepSeek-OCR-hf/run_dpsk_ocr.py`) with sample inputs to validate behaviour.
- Confirm `DeepSeek-OCR-vllm/config.py` values (model path, input/output paths, prompt, crop settings) are set appropriately for the test scenario.
- Spot-check generated Markdown/visual outputs in `OUTPUT_PATH` and inspect logs for warnings or slowdowns.
- No automated tests or linters exist; rely on manual runs and keep dependencies in sync with `requirements.txt` when touching setup code.