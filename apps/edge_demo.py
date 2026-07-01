"""Simple Gradio edge demo for MiniVision.

This lightweight demo wraps the functions in `minivision_core.api` so you can
upload an image, generate a caption, ask VQA questions, and assess traffic
safety.

Run: python apps/edge_demo.py

Requires: gradio, pillow (ipykernel and jupyter are separate)
"""

from typing import Optional
import importlib.util

from PIL import Image

import os
import socket
import sys
import shutil
import gradio as gr

# Ensure project root (parent of apps/) is on sys.path so imports like
# `minivision_core` work when running this script directly:
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
	sys.path.insert(0, PROJECT_ROOT)

from minivision_core.api import _clean_ocr_text, _extract_ocr_text, _to_concise_ocr, caption_with_debug, load_minivision, predict_accident_risk, vqa
from minivision_core.safety_predictor import AccidentPredictor


# Load a handle to the (baseline / stub) MiniVision model. This is lightweight
# and returns a stable API the notebooks and apps can call.
MODEL = load_minivision()


def run_caption(
	img: Optional[Image.Image],
	use_ocr_grounding: bool,
	ocr_caption_style: str,
	rewriter_provider: str,
	rewriter_model: str,
) -> tuple[str, str]:
	if img is None:
		return "No image provided.", "OCR status: no image provided."

	easyocr_available = bool(importlib.util.find_spec("easyocr"))
	pytesseract_available = bool(importlib.util.find_spec("pytesseract"))
	tesseract_cli_available = bool(shutil.which("tesseract"))
	ollama_cli_available = bool(shutil.which("ollama"))

	extracted_ocr = ""
	if use_ocr_grounding:
		raw_ocr = _extract_ocr_text(img)
		if ocr_caption_style == "concise":
			extracted_ocr = _to_concise_ocr(raw_ocr, max_tokens=10)
		else:
			extracted_ocr = _clean_ocr_text(raw_ocr, max_tokens=18)

	cap_result = caption_with_debug(
		MODEL,
		img,
		auto_extract_ocr=bool(use_ocr_grounding),
		ocr_caption_style=ocr_caption_style,
		rewriter_provider=rewriter_provider,
		rewriter_model=(rewriter_model or "").strip() or None,
		strict_grounding=True,
	)
	cap = cap_result.get("caption", "Traffic scene.")
	rewrite_debug = cap_result.get("rewrite_debug", {})
	rewriter_used = rewrite_debug.get("rewriter_used", "unknown")
	fallback_used = bool(rewrite_debug.get("fallback_used", False))
	fallback_reason = rewrite_debug.get("fallback_reason", "")
	strict_grounding_used = bool(rewrite_debug.get("strict_grounding", rewriter_provider != "ollama"))
	engine_status = (
		f"OCR engines - easyocr: {easyocr_available}, "
		f"pytesseract: {pytesseract_available}, "
		f"tesseract-cli: {tesseract_cli_available}, "
		f"ollama-cli: {ollama_cli_available}, "
		f"caption-ckpt-loaded: {bool(getattr(MODEL, 'caption_checkpoint_loaded', False))}, "
		f"caption-ckpt-path: {getattr(MODEL, 'caption_checkpoint_path', 'none')}, "
		f"caption-ckpt-mode: {getattr(MODEL, 'caption_checkpoint_mode', 'none')}, "
		f"rewriter: {rewriter_provider}, "
		f"rewriter-used: {rewriter_used}, "
		f"fallback-used: {fallback_used}, "
		f"strict-grounding: {strict_grounding_used}"
	)
	if fallback_used and fallback_reason:
		engine_status += f", fallback-reason: {fallback_reason}"
	if use_ocr_grounding:
		if extracted_ocr:
			ocr_status = f"{engine_status} | extracted: {extracted_ocr}"
		else:
			ocr_status = f"{engine_status} | extracted: none"
	else:
		ocr_status = f"{engine_status} | OCR grounding disabled"
	return cap, ocr_status


def run_safety(
	img: Optional[Image.Image],
	ocr_text: str,
	location_context: str,
	vehicle_count: int,
	use_neural: bool,
) -> str:
	if img is None:
		return "No image provided."
	try:
		location = location_context if location_context != "auto" else None
		prediction = predict_accident_risk(
			MODEL,
			img,
			ocr_text=(ocr_text or "").strip() or None,
			location_context=location,
			vehicle_count=int(vehicle_count),
			use_neural=use_neural,
		)
		return AccidentPredictor.format_report(prediction)
	except Exception as exc:
		return f"Safety pipeline error: {type(exc).__name__}: {exc}"


def run_vqa(img: Optional[Image.Image], question: str) -> str:
	if img is None:
		return "No image provided."
	if not question:
		return "Please enter a question."
	return vqa(MODEL, img, question)


def create_demo() -> gr.Blocks:
	demo = gr.Blocks()
	with demo:
		gr.Markdown("# MiniVision — Safety & Captioning Demo")
		gr.Markdown("UAE Traffic Scene Understanding")
		with gr.Row():
			img_in = gr.Image(type="pil", label="Upload an image")
			with gr.Column():
				with gr.Tabs():
					with gr.Tab("Safety Prediction"):
							safety_out = gr.Textbox(
								label="Safety Assessment",
								interactive=False,
								lines=14,
							)
							safety_btn = gr.Button("Analyze Safety")
							with gr.Accordion("Advanced overrides", open=False):
								ocr_text = gr.Textbox(
									label="OCR text, optional",
									placeholder="Paste visible sign text if you have it",
								)
								location_context = gr.Dropdown(
									choices=[
										"auto",
										"highway",
										"urban",
										"residential",
										"school",
										"parking",
										"roundabout",
									],
									value="auto",
									label="Location context",
								)
								vehicle_count = gr.Slider(
									minimum=1,
									maximum=20,
									value=1,
									step=1,
									label="Approx. vehicle count",
								)
								use_neural = gr.Checkbox(
									value=True,
									label="Use neural safety head when available",
								)

					with gr.Tab("Captioning"):
						use_ocr_grounding = gr.Checkbox(
							value=True,
							label="Use OCR Grounding",
						)
						ocr_caption_style = gr.Dropdown(
							choices=["concise", "exact"],
							value="concise",
							label="OCR Caption Style",
						)
						rewriter_provider = gr.Dropdown(
							choices=["none", "rule", "ollama"],
							value="rule",
							label="Caption Rewriter",
						)
						rewriter_model = gr.Textbox(
							label="Rewriter Model (optional)",
							value="llama3.2:3b",
							placeholder="llama3.2:3b",
						)
						caption_out = gr.Textbox(label="Generated Caption", interactive=False)
						ocr_debug_out = gr.Textbox(label="OCR Debug", interactive=False)
						caption_btn = gr.Button("Generate Caption")

					with gr.Tab("Q&A"):
						question = gr.Textbox(label="Ask a question about the image")
						vqa_out = gr.Textbox(label="Answer", interactive=False)
						vqa_btn = gr.Button("Ask")

			safety_btn.click(
				fn=run_safety,
				inputs=[img_in, ocr_text, location_context, vehicle_count, use_neural],
				outputs=safety_out,
			)
			caption_btn.click(
				fn=run_caption,
				inputs=[img_in, use_ocr_grounding, ocr_caption_style, rewriter_provider, rewriter_model],
				outputs=[caption_out, ocr_debug_out],
			)
			vqa_btn.click(fn=run_vqa, inputs=[img_in, question], outputs=vqa_out)

	return demo


def _find_free_port() -> int:
	with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
		sock.bind(("127.0.0.1", 0))
		return int(sock.getsockname()[1])


if __name__ == "__main__":
	demo = create_demo()
	port = _find_free_port()
	print(f"Starting Gradio app on http://127.0.0.1:{port}")
	demo.launch(server_name="127.0.0.1", server_port=port, share=False)
