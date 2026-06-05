import os
import time
import torch
from PIL import Image
import numpy as np
from transformers import CLIPProcessor, CLIPModel, TrOCRProcessor, VisionEncoderDecoderModel, AutoTokenizer, AutoModelForSeq2SeqLM

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(BACKEND_DIR, ".."))
MODELS_DIR = os.path.join(BACKEND_DIR, "models")
GREEK_TROCR_MODEL_DIR = os.path.join(MODELS_DIR, "greek_trocr")
TRIDIS_MODEL_DIR = os.path.join(MODELS_DIR, "tridis")
CUNEIFORM_MODEL_DIR = os.path.join(MODELS_DIR, "cuneiform")

# Test inputs
TEST_IMAGE_PATH = os.path.join(PROJECT_ROOT, "test_sources", "greek.jpg")
MOCK_HIEROGLYPH_PROMPT = "d-ir-p-t:n-t-r:z-p:t-p-y"
MOCK_CUNEIFORM_SIGN = "LUGAL KI AN"

def run_clip_benchmark(device):
    print(f"\n[BENCHMARK] Initializing CLIP Model on {device}...")
    model_name = "openai/clip-vit-base-patch32"
    model = CLIPModel.from_pretrained(model_name).to(device)
    processor = CLIPProcessor.from_pretrained(model_name)
    model.eval()
    
    # Load and prepare image
    img = Image.open(TEST_IMAGE_PATH).convert("RGB")
    descriptions = [
        "ancient Egyptian hieroglyphic writing with drawings of animals and humans",
        "ancient Greek alphabet script on papyrus or stone with polytonic symbols",
        "medieval Latin manuscript text written in ink on parchment",
        "ancient Mesopotamian cuneiform tablet with wedge-shaped markings in clay"
    ]
    
    inputs = processor(text=descriptions, images=img, return_tensors="pt", padding=True).to(device)
    
    # Warmup
    with torch.inference_mode():
        _ = model(**inputs)
    
    # Benchmark loop
    runs = 5
    start_time = time.time()
    with torch.inference_mode():
        for _ in range(runs):
            _ = model(**inputs)
    avg_time = (time.time() - start_time) / runs
    
    # Cleanup memory
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
        
    return avg_time

def run_greek_trocr_benchmark(device):
    print(f"\n[BENCHMARK] Initializing Greek TrOCR on {device}...")
    model_name = "rithwikn/trocr_greek_combined"
    model = VisionEncoderDecoderModel.from_pretrained(model_name, cache_dir=GREEK_TROCR_MODEL_DIR).to(device)
    processor = TrOCRProcessor.from_pretrained(model_name, cache_dir=GREEK_TROCR_MODEL_DIR)
    model.eval()
    
    # Use a dummy crop
    crop = Image.new("RGB", (384, 64), color="white")
    pixel_values = processor(images=crop, return_tensors="pt").pixel_values.to(device)
    
    # Warmup
    with torch.inference_mode():
        _ = model.generate(pixel_values, max_length=64)
    
    # Benchmark loop
    runs = 3
    start_time = time.time()
    with torch.inference_mode():
        for _ in range(runs):
            _ = model.generate(pixel_values, max_length=64, num_beams=4)
    avg_time = (time.time() - start_time) / runs
    
    # Cleanup memory
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
        
    return avg_time

def run_latin_tridis_benchmark(device):
    print(f"\n[BENCHMARK] Initializing Latin TRIDIS HTR on {device}...")
    model_name = "magistermilitum/tridis_HTR"
    model = VisionEncoderDecoderModel.from_pretrained(model_name, cache_dir=TRIDIS_MODEL_DIR).to(device)
    processor = TrOCRProcessor.from_pretrained(model_name, cache_dir=TRIDIS_MODEL_DIR)
    model.eval()
    
    # Use a dummy crop
    crop = Image.new("RGB", (384, 64), color="white")
    pixel_values = processor(images=crop, return_tensors="pt").pixel_values.to(device)
    
    # Warmup
    with torch.inference_mode():
        _ = model.generate(pixel_values, max_length=64)
    
    # Benchmark loop
    runs = 3
    start_time = time.time()
    with torch.inference_mode():
        for _ in range(runs):
            _ = model.generate(pixel_values, max_length=64, num_beams=4)
    avg_time = (time.time() - start_time) / runs
    
    # Cleanup memory
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
        
    return avg_time

def run_egyptian_translation_benchmark(device):
    print(f"\n[BENCHMARK] Initializing Egyptian Seq2Seq on {device}...")
    model_name = "AnushS/Hieroglyph-Translator-Using-Gardiner-Codes"
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model.eval()
    
    inputs = tokenizer(MOCK_HIEROGLYPH_PROMPT, return_tensors="pt", truncation=True, max_length=512)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # Warmup
    with torch.inference_mode():
        _ = model.generate(**inputs, max_new_tokens=64)
    
    # Benchmark loop
    runs = 5
    start_time = time.time()
    with torch.inference_mode():
        for _ in range(runs):
            _ = model.generate(**inputs, max_new_tokens=64, num_beams=4)
    avg_time = (time.time() - start_time) / runs
    
    # Cleanup memory
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
        
    return avg_time

def run_cuneiform_translation_benchmark(device):
    print(f"\n[BENCHMARK] Initializing Cuneiform T5 Translator on {device}...")
    model_name = "praeclarum/cuneiform"
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, cache_dir=CUNEIFORM_MODEL_DIR).to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=CUNEIFORM_MODEL_DIR)
    model.eval()
    
    inputs = tokenizer(MOCK_CUNEIFORM_SIGN, return_tensors="pt", max_length=512, truncation=True).input_ids.to(device)
    
    # Warmup
    with torch.inference_mode():
        _ = model.generate(inputs, max_new_tokens=64)
    
    # Benchmark loop
    runs = 5
    start_time = time.time()
    with torch.inference_mode():
        for _ in range(runs):
            _ = model.generate(inputs, max_new_tokens=64, num_beams=4)
    avg_time = (time.time() - start_time) / runs
    
    # Cleanup memory
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
        
    return avg_time

def main():
    print("=" * 60)
    print("         DECIPHERAI GPU VS CPU LATENCY BENCHMARK")
    print("=" * 60)
    
    if not torch.cuda.is_available():
        print("[ERROR] CUDA is not available on this machine. Cannot run GPU benchmark.")
        return
        
    gpu_name = torch.cuda.get_device_name(0)
    print(f"Device Name: {gpu_name}")
    print(f"CUDA Version: {torch.version.cuda}")
    print("=" * 60)
    
    results = {}
    
    # 1. CLIP Classifier
    results["CLIP Classifier"] = {
        "cpu": run_clip_benchmark("cpu"),
        "gpu": run_clip_benchmark("cuda")
    }
    
    # 2. Greek TrOCR
    results["Greek TrOCR (OCR)"] = {
        "cpu": run_greek_trocr_benchmark("cpu"),
        "gpu": run_greek_trocr_benchmark("cuda")
    }
    
    # 3. Latin TRIDIS HTR
    results["Latin TRIDIS (HTR)"] = {
        "cpu": run_latin_tridis_benchmark("cpu"),
        "gpu": run_latin_tridis_benchmark("cuda")
    }
    
    # 4. Egyptian T5 Translator
    results["Egyptian Translation"] = {
        "cpu": run_egyptian_translation_benchmark("cpu"),
        "gpu": run_egyptian_translation_benchmark("cuda")
    }
    
    # 5. Cuneiform Praeclarum T5
    results["Cuneiform Translation"] = {
        "cpu": run_cuneiform_translation_benchmark("cpu"),
        "gpu": run_cuneiform_translation_benchmark("cuda")
    }
    
    # Print markdown comparison table
    print("\n" + "=" * 60)
    print("                    BENCHMARK RESULTS REPORT")
    print("=" * 60 + "\n")
    
    report_lines = []
    report_lines.append("| Model / Task | CPU Avg Latency (s) | GPU Avg Latency (s) | Speedup Factor |")
    report_lines.append("|---|---|---|---|")
    
    for model_name, times in results.items():
        cpu_t = times["cpu"]
        gpu_t = times["gpu"]
        speedup = cpu_t / gpu_t if gpu_t > 0 else 0
        report_lines.append(f"| {model_name} | {cpu_t:.4f}s | {gpu_t:.4f}s | {speedup:.2f}x |")
        
    report = "\n".join(report_lines)
    print(report)
    print("\n" + "=" * 60)
    
    # Save report to a markdown file
    with open("benchmark_report.md", "w") as f:
        f.write("# DecipherAI Model Performance Benchmark Report\n\n")
        f.write(f"- **GPU Used**: {gpu_name}\n")
        f.write(f"- **CUDA Version**: {torch.version.cuda}\n")
        f.write(f"- **Date**: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write("Below is the performance comparison of the locally running neural network models in DecipherAI between the Intel/AMD CPU and NVIDIA GPU:\n\n")
        f.write(report)
        f.write("\n\n*Note: Speeds were averaged over multiple runs. Real-world end-to-end request speedup depends on layout parsing complexity (CPU bound) and external Groq LLM API latencies (network bound).*")
        
    print("Benchmark report saved to benchmark_report.md successfully.")

if __name__ == "__main__":
    main()
