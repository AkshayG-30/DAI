# DecipherAI (DAI) Server Requirements Specification

This document details the system, hardware, software, and external API requirements to host and run the DecipherAI stack in development, testing, and production environments.

---

## 1. System Architecture Overview
DecipherAI utilizes a hybrid architecture:
1.  **Local Neural Models**: Runs heavy script identification (CLIP), OCR/HTR (TrOCR base, TRIDIS HTR), and cuneiform translation (praeclarum/cuneiform) on local hardware.
2.  **Dynamic VRAM Manager**: Dynamically shifts inactive models to system RAM/disk and active models to GPU VRAM to minimize hardware resource conflicts.
3.  **Cloud-Grounded LLMs**: Leverages the Groq Cloud API for layout classification, etymology validations, and the conversational scholar chatbot sidebar.

---

## 2. Hardware Requirements

The resource consumption of the system is dominated by the Hugging Face transformer models (approx. 7.5 GB total active memory footprint on CPU/GPU when all processors are initialized).

### A. Minimal Specification (CPU-Only Fallback)
Useful for lightweight web previews, staging environments, or deployment to CPU instances (e.g. Hugging Face Spaces free tier).
*   **CPU**: 4+ Cores (Intel Core i5/AMD Ryzen 5, or modern Xeon/Epyc).
*   **System RAM**: **12 GB minimum** (to hold OS + Flask + React + models loaded sequentially).
*   **Disk Space**: **20 GB of free space** (Hugging Face cache + Node modules + system libraries).
*   **Performance expectation**: Script analysis and HTR takes **20s to 50s** per image.

### B. Recommended Specification (GPU Acceleration)
Ideal for standard local development and low-to-medium traffic multi-user deployments.
*   **CPU**: 6+ Cores (Intel Core i7/AMD Ryzen 7, or vCPU equivalents).
*   **System RAM**: **16 GB**.
*   **GPU**: Dedicated NVIDIA GPU with **at least 8 GB VRAM** (e.g., RTX 3060/4060, or Tesla T4 on cloud).
*   **Disk Drive**: **NVMe SSD** (highly recommended, as lazy loading reads 1.2 GB - 2.5 GB weights from disk dynamically on demand).
*   **Performance expectation**: Script analysis and HTR takes **2s to 6s** per image.

### C. Production Specification (High-Concurrence Serving)
Required for high-concurrence production environments or low-latency academic servers.
*   **CPU**: 8+ Cores (AMD EPYC or Intel Xeon).
*   **System RAM**: **32 GB** (to handle system caching, worker process pooling, and concurrent user sessions).
*   **GPU**: NVIDIA Enterprise GPU with **16 GB+ VRAM** (e.g. NVIDIA RTX 4080, A10G, A40, or L4).
*   **VRAM Configuration**: Disable the dynamic offloader (`utils.gpu_diagnostics.reclaim_vram_for`) and load all four core models directly into VRAM permanently.
*   **Disk Drive**: **High-speed PCIe Gen4 NVMe SSD**.
*   **Performance expectation**: Script analysis and HTR takes **<1.5s** per image.

---

## 3. Software Requirements

### A. Operating Systems
*   **Development**: Windows 10/11, macOS (Neural models will default to CPU/MPS; CUDA is unavailable on macOS), or Ubuntu 22.04 LTS.
*   **Production**: Ubuntu 22.04/24.04 LTS or Debian 12 (configured with NVIDIA Container Toolkit for Dockerized deployments).

### B. Runtime Environments
*   **Python**: Version **3.10 to 3.12** (Python 3.12.10 is running and tested).
*   **Node.js**: Version **v18+** (v20+ recommended) for React frontend.
*   **Tesseract OCR Engine**:
    *   Tesseract 5.0+ must be installed on the system path.
    *   On Ubuntu: `sudo apt-get install tesseract-ocr`
    *   On Windows: Install v5.x via UB Mannheim and add it to the system environment path.

### C. CUDA & GPU Drivers (NVIDIA only)
*   **NVIDIA Driver**: Version **530+** (supporting CUDA 12.x runtimes).
*   **CUDA Toolkit**: Version **11.8 to 12.4** (CUDA 12.1 is highly recommended to align with standard PyTorch wheels).

---

## 4. Key Python Package Dependencies
These packages are automatically installed via `requirements.txt`:
*   `torch` and `torchvision`: Python ML frameworks (must be built with CUDA support for GPU acceleration).
*   `transformers`: Hugging Face transformers runner.
*   `pytesseract` and `opencv-python`: OCR wrapper and image preprocessing libraries.
*   `flask` and `flask-cors`: Web server core.
*   `groq`: SDK for high-speed cloud LLM inference.
*   `python-dotenv`: Environment configuration manager.

---

## 5. Cloud API Dependencies
*   **Groq API Key**: Essential for all layout classification, translation verification, and time-period query validations. Needs access to `meta-llama/llama-4-scout-17b-16e-instruct` and `llama-3.2-90b-vision-preview` models.
*   **Hugging Face Hub Connection**: The server requires internet access during the very first run to pull model weights from the Hugging Face Hub. Once downloaded, all models run locally offline from the disk cache.
