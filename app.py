import gradio as gr
import torch
import json
import re
import cv2
import numpy as np
from PIL import Image
from transformers import AutoProcessor
from unsloth import FastVisionModel

# Define your Hugging Face model path
MODEL_ID = "deepranjanbharali/Forgery-VLM-3B"

# 1. Load the model and processor
model, tokenizer = FastVisionModel.from_pretrained(
    MODEL_ID,
    load_in_4bit=True,
    device_map="auto"
)

# Put Unsloth into inference mode to prevent VRAM spikes
FastVisionModel.for_inference(model)
processor = AutoProcessor.from_pretrained("unsloth/Qwen2.5-VL-3B-Instruct-bnb-4bit")

def draw_bbox(image, bbox_list):
    """Draws a red bounding box over the tampered region."""
    img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    x1, y1, x2, y2 = bbox_list
    cv2.rectangle(img_cv, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 3)
    return Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))

@torch.inference_mode()
def detect_forgery(image):
    if image is None:
        return None, "Please upload an image."

    # Resize massive A4 document scans to prevent OOM crashes
    max_size = 1024
    if max(image.size) > max_size:
        image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": "Detect any forged regions in this document. Return the coordinates of the forgery and explain the anomaly."}
            ]
        }
    ]
    
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    
    inputs = processor(
        text=[text],
        images=[image], 
        padding=True,
        return_tensors="pt"
    ).to("cuda")
    
    generated_ids = model.generate(**inputs, max_new_tokens=128)
    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    
    output_text = processor.batch_decode(
        generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]
    
    try:
        match = re.search(r'\{.*\}', output_text, re.DOTALL)
        if match:
            data = json.loads(match.group(0))
            bbox = data.get("box_2d", [])
            explanation = data.get("explanation", output_text)
            
            if len(bbox) == 4:
                out_image = draw_bbox(image, bbox)
                return out_image, explanation
    except Exception:
        return image, f"Failed to parse coordinates. Raw output: {output_text}"
        
    return image, output_text

# Build the UI
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🔍 Forensic VLM: Document Forgery Detection")
    gr.Markdown("Upload an ID or document. The fine-tuned Qwen2.5-VL model will detect anomalies, highlight the tampered region, and provide a forensic explanation.")
    
    with gr.Row():
        with gr.Column():
            input_img = gr.Image(type="pil", label="Upload Document")
            submit_btn = gr.Button("Analyze Document", variant="primary")
        with gr.Column():
            output_img = gr.Image(type="pil", label="Detection Map")
            output_text = gr.Textbox(label="Forensic Explanation", lines=4)
            
    submit_btn.click(fn=detect_forgery, inputs=input_img, outputs=[output_img, output_text])

if __name__ == "__main__":
    demo.launch(share=True)