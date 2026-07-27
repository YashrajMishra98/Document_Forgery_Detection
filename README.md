# 🔍 Forensic VLM: Document Forgery Detection

An end-to-end computer vision project that fine-tunes a Vision-Language Model (VLM) to detect, localize, and explain digital tampering in official documents and ID cards.

## 🚀 Executive Summary
Traditional image forgery models simply return a binary label (Authentic vs. Forged). To provide actionable value in an automated document understanding pipeline, this project utilizes **Qwen2.5-VL-3B** fine-tuned via 4-bit QLoRA to visually ground the anomaly. 

Instead of just flagging a document, the model:
1. Detects the digital artifacts of forgery (e.g., mismatched compression halos, misaligned text baselines).
2. Outputs exact spatial coordinates (`[x1, y1, x2, y2]`) pointing to the tampered region.
3. Generates a natural language forensic explanation of *why* the region looks suspicious.

## 🛠 Tech Stack
* **Model:** `Qwen2.5-VL-3B-Instruct`
* **Training Framework:** Unsloth & Hugging Face `trl` (4-bit QLoRA)
* **Computer Vision:** OpenCV, PIL
* **Frontend:** Gradio Web UI
* **Dataset:** IDNet-2025 (Synthetic Document Splicing/Inpainting)

## 🧠 Methodology
1. **Data Preprocessing:** Translated raw synthetic image metadata into strict conversational JSONL formats required for VLM chat templates.
2. **LoRA Fine-Tuning:** Applied Low-Rank Adaptation (LoRA) to both the vision and language layers of the Qwen model. Training was optimized using Unsloth on a single 16GB consumer GPU (T4/RTX 4060).
3. **Inference Pipeline:** Built a custom PyTorch inference script that parses the VLM's JSON-formatted coordinate output and uses OpenCV to dynamically render bounding boxes over the original image.

## 💻 How to Run Locally

1. Clone the repository:
```bash
git clone [https://github.com/Deepranjan-Bharali/Document-Forgery-Detection-VLM.git](https://github.com/Deepranjan-Bharali/Document-Forgery-Detection-VLM.git)
cd Document-Forgery-Detection-VLM