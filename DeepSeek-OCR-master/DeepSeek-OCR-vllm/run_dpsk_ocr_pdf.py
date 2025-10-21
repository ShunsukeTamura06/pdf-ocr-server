import io
import os
import re
import tempfile
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, TypedDict, Union

import fitz
import img2pdf
import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

if torch.version.cuda == "11.8":
    os.environ["TRITON_PTXAS_PATH"] = "/usr/local/cuda-11.8/bin/ptxas"
os.environ["VLLM_USE_V1"] = "0"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

from config import (CROP_MODE, INPUT_PATH, MAX_CONCURRENCY,
                    MODEL_PATH, NUM_WORKERS, OUTPUT_PATH, PROMPT,
                    SKIP_REPEAT)
from deepseek_ocr import DeepseekOCRForCausalLM
from process.image_process import DeepseekOCRProcessor
from process.ngram_norepeat import NoRepeatNGramLogitsProcessor
from vllm import LLM, SamplingParams
from vllm.model_executor.models.registry import ModelRegistry

ModelRegistry.register_model("DeepseekOCRForCausalLM", DeepseekOCRForCausalLM)

llm = LLM(
    model=MODEL_PATH,
    hf_overrides={"architectures": ["DeepseekOCRForCausalLM"]},
    block_size=256,
    enforce_eager=False,
    trust_remote_code=True,
    max_model_len=8192,
    swap_space=0,
    max_num_seqs=MAX_CONCURRENCY,
    tensor_parallel_size=1,
    gpu_memory_utilization=0.9,
    disable_mm_preprocessor_cache=True,
)

logits_processors = [
    NoRepeatNGramLogitsProcessor(
        ngram_size=20, window_size=50, whitelist_token_ids={128821, 128822}
    )
]

sampling_params = SamplingParams(
    temperature=0.0,
    max_tokens=8192,
    logits_processors=logits_processors,
    skip_special_tokens=False,
    include_stop_str_in_output=True,
)

PAGE_BREAK = "\n<--- Page Split --->"


class Colors:
    RED = "\033[31m"
    GREEN = "\033[32m"
    YELLOW = "\033[33m"
    BLUE = "\033[34m"
    RESET = "\033[0m"


class OCRRunResult(TypedDict, total=False):
    markdown: str
    detection_markdown: str
    markdown_path: str
    detection_markdown_path: str
    layout_pdf_path: str
    output_dir: str


PDFInput = Union[str, Path, bytes]


def pdf_to_images_high_quality(
    pdf_input: PDFInput, dpi: int = 144, image_format: str = "PNG"
) -> List[Image.Image]:
    images: List[Image.Image] = []

    if isinstance(pdf_input, (str, os.PathLike)):
        pdf_document = fitz.open(pdf_input)
    elif isinstance(pdf_input, (bytes, bytearray)):
        pdf_document = fitz.open(stream=pdf_input, filetype="pdf")
    else:
        raise TypeError("pdf_input must be a filesystem path or PDF bytes")

    try:
        zoom = dpi / 72.0
        matrix = fitz.Matrix(zoom, zoom)

        for page in pdf_document:
            pixmap = page.get_pixmap(matrix=matrix, alpha=False)
            Image.MAX_IMAGE_PIXELS = None

            img_data = pixmap.tobytes("png")
            image = Image.open(io.BytesIO(img_data))

            if image_format.upper() != "PNG" and image.mode in {"RGBA", "LA"}:
                background = Image.new("RGB", image.size, (255, 255, 255))
                background.paste(
                    image,
                    mask=image.split()[-1] if image.mode == "RGBA" else None,
                )
                image = background

            images.append(image)
    finally:
        pdf_document.close()

    return images


def pil_to_pdf_img2pdf(pil_images: Sequence[Image.Image], output_path: Union[str, Path]) -> None:
    if not pil_images:
        return

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    image_bytes_list: List[bytes] = []

    for image in pil_images:
        if image.mode != "RGB":
            image = image.convert("RGB")

        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=95)
        image_bytes_list.append(buffer.getvalue())

    pdf_bytes = img2pdf.convert(image_bytes_list)
    output_path.write_bytes(pdf_bytes)


def re_match(text: str) -> Tuple[List[Tuple[str, str, str]], List[str], List[str]]:
    pattern = r'(<\|ref\|>(.*?)<\|/ref\|><\|det\|>(.*?)<\|/det\|>)'
    matches = re.findall(pattern, text, re.DOTALL)

    matches_image: List[str] = []
    matches_other: List[str] = []

    for match in matches:
        if "<|ref|>image<|/ref|>" in match[0]:
            matches_image.append(match[0])
        else:
            matches_other.append(match[0])

    return matches, matches_image, matches_other


def extract_coordinates_and_label(
    ref_text: Tuple[str, str, str], image_width: int, image_height: int
) -> Optional[Tuple[str, List[List[int]]]]:
    try:
        label_type = ref_text[1]
        coordinates = eval(ref_text[2])
        return label_type, coordinates
    except Exception:
        return None


def process_grounding_refs(
    image: Image.Image,
    refs: Sequence[Tuple[str, str, str]],
    page_index: int,
    *,
    images_dir: Optional[Path] = None,
    return_annotated: bool = False,
) -> Optional[Image.Image]:
    if not refs:
        return image.copy() if return_annotated else None

    annotated = image.copy() if return_annotated else None
    overlay = None
    draw = draw_overlay = font = None

    if return_annotated:
        draw = ImageDraw.Draw(annotated)
        overlay = Image.new("RGBA", annotated.size, (0, 0, 0, 0))
        draw_overlay = ImageDraw.Draw(overlay)
        font = ImageFont.load_default()

    if images_dir is not None:
        images_dir.mkdir(parents=True, exist_ok=True)

    image_width, image_height = image.size
    image_counter = 0

    for ref in refs:
        parsed = extract_coordinates_and_label(ref, image_width, image_height)
        if not parsed:
            continue

        label_type, points_list = parsed
        color = (
            int(np.random.randint(0, 200)),
            int(np.random.randint(0, 200)),
            int(np.random.randint(0, 255)),
        )
        color_a = color + (20,)

        for points in points_list:
            x1, y1, x2, y2 = points

            x1 = int(x1 / 999 * image_width)
            y1 = int(y1 / 999 * image_height)
            x2 = int(x2 / 999 * image_width)
            y2 = int(y2 / 999 * image_height)

            if label_type == "image" and images_dir is not None:
                cropped = image.crop((x1, y1, x2, y2))
                crop_path = images_dir / f"{page_index}_{image_counter}.jpg"
                cropped.save(str(crop_path))
                image_counter += 1

            if return_annotated and draw and draw_overlay and font:
                if label_type == "title":
                    draw.rectangle([x1, y1, x2, y2], outline=color, width=4)
                    draw_overlay.rectangle(
                        [x1, y1, x2, y2], fill=color_a, outline=(0, 0, 0, 0), width=1
                    )
                else:
                    draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
                    draw_overlay.rectangle(
                        [x1, y1, x2, y2], fill=color_a, outline=(0, 0, 0, 0), width=1
                    )

                text_x = x1
                text_y = max(0, y1 - 15)
                text_bbox = draw.textbbox((0, 0), label_type, font=font)
                text_width = text_bbox[2] - text_bbox[0]
                text_height = text_bbox[3] - text_bbox[1]
                draw.rectangle(
                    [text_x, text_y, text_x + text_width, text_y + text_height],
                    fill=(255, 255, 255, 30),
                )
                draw.text((text_x, text_y), label_type, font=font, fill=color)

    if return_annotated and annotated is not None and overlay is not None:
        annotated.paste(overlay, (0, 0), overlay)
        return annotated

    return None


def process_single_image(task: Tuple[Image.Image, str]) -> Dict[str, object]:
    image, prompt = task
    processor = DeepseekOCRProcessor()
    return {
        "prompt": prompt,
        "multi_modal_data": {
            "image": processor.tokenize_with_images(
                images=[image], bos=True, eos=True, cropping=CROP_MODE
            )
        },
    }


def build_batch_inputs(
    images: Sequence[Image.Image], prompt: str, use_tqdm: bool
) -> List[Dict[str, object]]:
    tasks = ((image, prompt) for image in images)
    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
        iterator = executor.map(process_single_image, tasks)
        if use_tqdm:
            iterator = tqdm(iterator, total=len(images), desc="Pre-processed images")
        return list(iterator)


def _resolve_output_dir(output_dir: Optional[Union[str, Path]]) -> Optional[Path]:
    if output_dir and str(output_dir).strip():
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path
    return None


def run_pdf_ocr(
    pdf_input: PDFInput,
    *,
    pdf_name: Optional[str] = None,
    prompt: str = PROMPT,
    skip_repeat: bool = SKIP_REPEAT,
    output_dir: Optional[Union[str, Path]] = None,
    save_markdown: bool = False,
    save_detection_markdown: bool = False,
    save_layout_pdf: bool = False,
    use_tqdm: bool = False,
) -> OCRRunResult:
    images = pdf_to_images_high_quality(pdf_input)
    if not images:
        raise ValueError("No pages were extracted from the provided PDF.")

    batch_inputs = build_batch_inputs(images, prompt, use_tqdm)
    outputs_list = llm.generate(batch_inputs, sampling_params=sampling_params)

    output_path = _resolve_output_dir(output_dir)
    images_dir = output_path / "images" if output_path else None

    detection_sections: List[str] = []
    markdown_sections: List[str] = []
    annotated_images: List[Image.Image] = []

    page_counter = 0
    for output, page_image in zip(outputs_list, images):
        content = output.outputs[0].text

        if "<｜end▁of▁sentence｜>" in content:
            content = content.replace("<｜end▁of▁sentence｜>", "")
        elif skip_repeat:
            continue

        detection_sections.append(content + f"\n{PAGE_BREAK}\n")

        matches_ref, matches_images, matches_other = re_match(content)

        should_draw = (images_dir is not None) or (save_layout_pdf and output_path is not None)
        if should_draw and matches_ref:
            annotated = process_grounding_refs(
                page_image.copy(),
                matches_ref,
                page_counter,
                images_dir=images_dir,
                return_annotated=bool(save_layout_pdf and output_path is not None),
            )
            if annotated is not None:
                annotated_images.append(annotated)

        page_markdown = content

        for idx, match_image in enumerate(matches_images):
            replacement = ""
            if images_dir is not None:
                replacement = f"![](images/{page_counter}_{idx}.jpg)\n"
            page_markdown = page_markdown.replace(match_image, replacement)

        for match_other in matches_other:
            page_markdown = (
                page_markdown.replace(match_other, "")
                .replace("\\coloneqq", ":=")
                .replace("\\eqqcolon", "=:")
                .replace("\n\n\n\n", "\n\n")
                .replace("\n\n\n", "\n\n")
            )

        markdown_sections.append(page_markdown + f"\n{PAGE_BREAK}\n")
        page_counter += 1

    markdown_text = "".join(markdown_sections)
    detection_text = "".join(detection_sections)

    pdf_filename = Path(pdf_name) if pdf_name else Path("output.pdf")
    stem = pdf_filename.stem or "output"

    markdown_path = detection_path = layout_path = None

    if output_path is not None:
        if save_markdown:
            markdown_path = output_path / f"{stem}.mmd"
            markdown_path.write_text(markdown_text, encoding="utf-8")

        if save_detection_markdown:
            detection_path = output_path / f"{stem}_det.mmd"
            detection_path.write_text(detection_text, encoding="utf-8")

        if save_layout_pdf and annotated_images:
            layout_path = output_path / f"{stem}_layouts.pdf"
            pil_to_pdf_img2pdf(annotated_images, layout_path)

    result: OCRRunResult = {
        "markdown": markdown_text,
        "detection_markdown": detection_text,
    }

    if markdown_path is not None:
        result["markdown_path"] = str(markdown_path)
    if detection_path is not None:
        result["detection_markdown_path"] = str(detection_path)
    if layout_path is not None:
        result["layout_pdf_path"] = str(layout_path)
    if output_path is not None:
        result["output_dir"] = str(output_path)

    return result


app = FastAPI(title="DeepSeek OCR PDF API")


@app.post("/ocr/pdf")
async def ocr_pdf(
    file: UploadFile = File(...), save_outputs: bool = False
) -> Dict[str, str]:
    pdf_bytes = await file.read()
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    pdf_name = file.filename or "uploaded.pdf"

    output_dir: Optional[Path] = None
    if save_outputs:
        base_dir = Path(OUTPUT_PATH) if OUTPUT_PATH else Path(tempfile.gettempdir()) / "deepseek_ocr"
        base_dir.mkdir(parents=True, exist_ok=True)
        output_dir = base_dir / uuid.uuid4().hex

    try:
        result = run_pdf_ocr(
            pdf_bytes,
            pdf_name=pdf_name,
            output_dir=output_dir,
            save_markdown=save_outputs,
            save_detection_markdown=save_outputs,
            save_layout_pdf=save_outputs,
            use_tqdm=False,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    response: Dict[str, str] = {"markdown": result.get("markdown", "")}

    detection_markdown = result.get("detection_markdown")
    if detection_markdown:
        response["detection_markdown"] = detection_markdown

    if output_dir:
        response["output_dir"] = result.get("output_dir", str(output_dir))
        if "markdown_path" in result:
            response["markdown_path"] = result["markdown_path"]
        if "detection_markdown_path" in result:
            response["detection_markdown_path"] = result["detection_markdown_path"]
        if "layout_pdf_path" in result:
            response["layout_pdf_path"] = result["layout_pdf_path"]

    return response


def _cli_main() -> None:
    if not INPUT_PATH:
        raise ValueError("INPUT_PATH is empty. Please set INPUT_PATH in config.py.")
    if not OUTPUT_PATH:
        raise ValueError("OUTPUT_PATH is empty. Please set OUTPUT_PATH in config.py.")

    print(f"{Colors.RED}PDF loading .....{Colors.RESET}")

    result = run_pdf_ocr(
        INPUT_PATH,
        pdf_name=Path(INPUT_PATH).name,
        output_dir=OUTPUT_PATH,
        save_markdown=True,
        save_detection_markdown=True,
        save_layout_pdf=True,
        use_tqdm=True,
    )

    print(
        f"{Colors.GREEN}Markdown saved to {result.get('markdown_path')}\n"
        f"Detection markdown saved to {result.get('detection_markdown_path')}\n"
        f"Layout PDF saved to {result.get('layout_pdf_path')}\n{Colors.RESET}"
    )


if __name__ == "__main__":
    _cli_main()
