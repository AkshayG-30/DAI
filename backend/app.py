import os
import sys
import tempfile
from dotenv import load_dotenv

# Safe stdout/stderr wrapper to prevent OSError: [Errno 22] when stdout pipe is closed/unbuffered in background
class SafeStream:
    def __init__(self, original_stream):
        self.original_stream = original_stream

    def write(self, data):
        try:
            if self.original_stream:
                self.original_stream.write(data)
        except OSError as e:
            if e.errno != 22:
                raise

    def flush(self):
        try:
            if self.original_stream:
                self.original_stream.flush()
        except OSError:
            pass

    def __getattr__(self, attr):
        return getattr(self.original_stream, attr)

sys.stdout = SafeStream(sys.stdout)
sys.stderr = SafeStream(sys.stderr)

# Load .env variables (including HF_HOME and GROQ_API_KEY) before imports
load_dotenv()

from flask import Flask, request, jsonify
from flask_cors import CORS

# Import modular components
from config import Config
from models.groq_client import GroqClient
from models.clip_classifier import CLIPClassifier
from models.tesseract_ocr import TesseractOCR
from models.huggingface_models import HuggingFaceModels
from services.groq_vision_classifier import GroqVisionScriptClassifier
from services.script_detector import ScriptDetectionService
from utils.image_utils import validate_image
from utils.text_utils import clean_text
from processors.cuneiform_processor import CuneiformProcessor
from utils.gpu_diagnostics import log_gpu_info

# Initialize Flask app
app = Flask(__name__)

# CORS — restrict origins in production via ALLOWED_ORIGINS env var
# Example: ALLOWED_ORIGINS=https://your-frontend.vercel.app,https://custom-domain.com
allowed_origins = os.getenv(
    "ALLOWED_ORIGINS",
    "http://localhost:3000,http://localhost:5173,http://localhost:5000"
)
CORS(app, origins=allowed_origins.split(","))

# Global components
import threading
config = Config()
groq_client = None
clip_classifier = None
hf_models = None
script_detector = None
cuneiform_processor = None
references = {}

# Live model preloading status tracking
model_status = {
    "status": "loading",
    "groq": "pending",
    "clip": "pending",
    "translator": "pending",
    "cuneiform": "pending",
    "script_detector": "pending"
}


def load_references():
    """Load references from JSON file"""
    global references
    try:
        import json
        with open(config.REFERENCES_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        references = {
            "egypt_symbol_notes": data.get("egypt_symbol_notes", {}),
            "greek_symbol_notes": data.get("greek_symbol_notes", {}),
            "greek_hint": data.get("greek_hint", "If no specific character note is found, treat as lexical marker considering diacriticals (breathing marks, accents, vowel quantity) which affect pronunciation, meaning, and grammatical function in ancient Greek texts."),
            "latin_symbol_notes": data.get("latin_symbol_notes", {}),
            "latin_hint": data.get("latin_hint", "If no specific character note is found, consider standard Latin letters or medieval scribal abbreviations."),
            # Cuneiform references
            "cuneiform_symbol_notes": data.get("cuneiform_symbol_notes", {}),
            "cuneiform_hint": data.get("cuneiform_hint", "Cuneiform signs represent syllables, words, or concepts in ancient Mesopotamian languages (Sumerian, Akkadian, etc.)")
        }

        print(f"[INFO] Loaded references from {config.REFERENCES_PATH}")
    except Exception as e:
        print(f"[WARN] Failed to load references: {e}")
        references = {
            "egypt_symbol_notes": {},
            "greek_symbol_notes": {},
            "greek_hint": "Possible Greek lexical marker.",
            "latin_symbol_notes": {},
            "latin_hint": "Latin scribal practice.",
            "cuneiform_symbol_notes": {},
            "cuneiform_hint": "Ancient cuneiform sign."
        }


def initialize_models_async():
    """Load models sequentially in the background to prevent blocking Flask startup"""
    global groq_client, clip_classifier, hf_models, script_detector, cuneiform_processor, model_status
    try:
        print("[INFO] Background model preloading thread started...")
        
        # Log GPU Diagnostics
        log_gpu_info()
        
        # Load references first
        load_references()
        
        # Groq
        model_status["groq"] = "loading"
        groq_client = GroqClient()
        model_status["groq"] = "ready" if groq_client.is_available() else "unavailable"
        print(f"[INFO] Groq client initialization complete: {model_status['groq']}")
        
        # CLIP
        model_status["clip"] = "loading"
        clip_classifier = CLIPClassifier()
        model_status["clip"] = "ready" if (clip_classifier and clip_classifier.pipeline is not None) else "failed"
        print(f"[INFO] CLIP classifier initialization complete: {model_status['clip']}")
        
        # HF Translator
        model_status["translator"] = "loading"
        hf_models = HuggingFaceModels()
        model_status["translator"] = "ready" if (hf_models and hf_models.get_translator() is not None) else "failed"
        print(f"[INFO] Hugging Face models initialization complete: {model_status['translator']}")
        
        # Cuneiform Processor
        model_status["cuneiform"] = "loading"
        try:
            print("[INFO] Initializing cuneiform processor...")
            cuneiform_processor = CuneiformProcessor(
                groq_client=groq_client,
                references=references,
                clip_classifier=clip_classifier
            )
            model_status["cuneiform"] = "ready" if cuneiform_processor.cuneiform_available else "unavailable"
        except Exception as e:
            print(f"[ERROR] Failed to initialize cuneiform processor: {e}")
            model_status["cuneiform"] = "failed"
            cuneiform_processor = None
        print(f"[INFO] Cuneiform processor initialization complete: {model_status['cuneiform']}")
        
        # Script Detection Service
        model_status["script_detector"] = "loading"
        script_detector = ScriptDetectionService(
            groq_client=groq_client,
            references=references,
            clip_classifier=clip_classifier,
            translator_pipe=hf_models.get_translator(),
            cuneiform_processor=cuneiform_processor
        )
        model_status["script_detector"] = "ready"
        print(f"[INFO] Script detection service initialization complete: {model_status['script_detector']}")
        
        model_status["status"] = "ready"
        print("[SUCCESS] All models initialized successfully in the background")
        
    except Exception as e:
        model_status["status"] = "failed"
        print(f"[ERROR] Critical failure in background model initialization: {e}")


def initialize_models():
    """Spawn background thread to load models"""
    print("[INFO] Spawning background thread for model initialization...")
    model_status["status"] = "loading"
    threading.Thread(target=initialize_models_async, daemon=True).start()


@app.route('/analyze', methods=['POST'])
def analyze():
    """Main analysis endpoint with Groq Vision classification"""
    tmp_path = None
    
    try:
        # Check if models are fully loaded
        if model_status["status"] != "ready":
            return jsonify({
                "error": "Models are still loading in the background. Please try again in a few moments.",
                "status": "loading",
                "models_status": model_status
            }), 503

        # Validate request
        if 'image' not in request.files:
            return jsonify({"error": "No image uploaded"}), 400
        
        img_file = request.files['image']
        if img_file.filename == '':
            return jsonify({"error": "Empty filename"}), 400
        
        # Validate image file
        try:
            validate_image(img_file)
        except ValueError as e:
            return jsonify({"error": str(e)}), 400
        
        # Save temporary file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
            tmp_path = tmp.name
            img_file.save(tmp_path)
        
        # Process image with Groq Vision classification
        result = script_detector.detect_and_process(tmp_path)
        
        if not result:
            return jsonify({"error": "Could not process image"}), 500
        
        # Get Vision classification info
        vision_classification = result.get('vision_classification', 'unknown')
        classification_method = result.get('classification_method', 'unknown')
        classification_confidence = result.get('classification_confidence', 0.0)
        script_type = result.get('script_type', 'egyptian')
        
        # Base response with Vision classification info
        base_response = {
            "script_type": script_type,
            "vision_classification": vision_classification,
            "classification_method": classification_method,
            "classification_confidence": classification_confidence,
            "confidence": result.get('confidence', 0.0),
            "historical_context": result.get('historical_context', {}),
            "creative_story": result.get('creative_story', ''),
            "model_used": "llama-3.2-90b-vision-preview"
        }
        
        # Handle cuneiform processing
        if script_type == 'cuneiform':
            if not cuneiform_processor or not cuneiform_processor.cuneiform_available:
                return jsonify({
                    **base_response,
                    "error": "Cuneiform processing unavailable",
                    "labels": [],
                    "gardiner_codes": [],
                    "translation": "Cuneiform translation model not available",
                    "translation_ok": False
                }), 200
            
            try:
                # Process cuneiform text
                processed_result = result.get('processed_result', {})
                cuneiform_text = processed_result.get('text', '')
                
                # Translate cuneiform to English
                translation = ""
                translation_ok = False
                
                if cuneiform_text and len(cuneiform_text.strip()) > 2:
                    print(f"[INFO] Translating cuneiform: {cuneiform_text[:50]}...")
                    translation = cuneiform_processor.translate_cuneiform(cuneiform_text)
                    translation_ok = bool(translation and not translation.startswith("Error"))
                else:
                    translation = "No readable cuneiform text extracted"
                
                # Build cuneiform response
                response_data = {
                    **base_response,
                    "labels": [],
                    "gardiner_codes": [],
                    "translation": translation,
                    "translation_ok": translation_ok,
                    "cuneiform_text": cuneiform_text,
                    "validation": {
                        "quality_score": processed_result.get('validation', {}).get('quality_score', 0.0),
                        "cuneiform_ratio": processed_result.get('validation', {}).get('cuneiform_ratio', 0.0),
                        "atf_ratio": processed_result.get('validation', {}).get('atf_ratio', 0.0),
                        "char_analysis": processed_result.get('char_analysis', {}),
                        "ocr_method": "praeclarum/cuneiform (T5-based translation)",
                        "supports_translation": True,
                        "input_format": processed_result.get('char_analysis', {}).get('text_format', 'Unknown')
                    }
                }
                
                return jsonify(response_data)
                
            except Exception as e:
                print(f"[ERROR] Cuneiform processing failed: {e}")
                return jsonify({
                    **base_response,
                    "error": f"Cuneiform processing error: {str(e)}",
                    "labels": [],
                    "gardiner_codes": [],
                    "translation": "Cuneiform processing failed",
                    "translation_ok": False
                }), 200
        
        elif script_type in ['greek', 'latin']:
            processed_result = result.get('processed_result', {})
            validation = processed_result.get('validation', {})
            
            response_data = {
                **base_response,
                "labels": [],
                "gardiner_codes": [],
                "translation": processed_result.get('text', ''),
                "translation_ok": True,
            }
            
            # Add enhanced validation info for Greek
            if script_type == 'greek':
                response_data["validation"] = {
                    "quality_score": validation.get('quality_score', 0.0),
                    "greek_ratio": validation.get('greek_ratio', 0.0),
                    "has_polytonic": validation.get('has_polytonic', False),
                    "char_analysis": processed_result.get('char_analysis', {}),
                    "ocr_method": "ancient_greek_ocr" if validation.get('quality_score', 0) > 0.7 else "standard_greek_ocr"
                }
            
            elif script_type == 'latin':
                response_data["validation"] = {
                    "quality_score": validation.get('quality_score', 0.0),
                    "latin_ratio": validation.get('latin_ratio', 0.0),
                    "trocr_used": validation.get('tridis_used', False) or (validation.get('ocr_method') in ['trocr-base-latin', 'tridis_HTR']),
                    "char_analysis": processed_result.get('char_analysis', {}),
                    "ocr_method": validation.get('ocr_method', 'standard_latin_ocr'),
                    "writing_style": validation.get('writing_style', 'cursive')
                }

            
            return jsonify(response_data)
        
        else:  # Egyptian
            processed = result['processed_result']
            return jsonify({
                **base_response,
                "labels": processed['labels'],
                "gardiner_codes": processed['codes'],
                "translation": processed['translation'],
                "translation_ok": processed['translation_ok']
            })
    
    except Exception as e:
        print(f"[ERROR] Analysis failed: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"error": "Processing failed"}), 500
    
    finally:
        # Cleanup temporary file
        if tmp_path:
            try:
                os.remove(tmp_path)
            except Exception:
                pass


@app.route('/chat', methods=['POST'])
def chat():
    """Chatbot endpoint for manuscript queries and general dialogue"""
    try:
        data = request.get_json() or {}
        message = data.get("message", "")
        history = data.get("history", [])
        context = data.get("context", "")
        
        if not message:
            return jsonify({"error": "Message is required"}), 400
            
        system_prompt = (
            "You are DecipherAI's helpful historical assistant. You are an expert paleographer and historian.\n"
            "Answer the user's questions about ancient scripts, translations, and history in a helpful, "
            "academic yet accessible manner. Cite historical sources when appropriate."
        )
        if context:
            system_prompt += f"\n\nHere is the context of the current manuscript translation:\n{context}"
            
        if not groq_client or not groq_client.is_available():
            reply = (
                f"Thank you for your question: '{message}'. I'm currently running in offline fallback mode "
                f"because the Groq API key is not set. Once configured, I will be able to answer all your "
                f"scholarly questions about the translated scripts, historical context, and paleography in real time!"
            )
        else:
            prompt = ""
            for turn in history[-5:]:
                role = turn.get("role", "user")
                content = turn.get("content", "")
                prompt += f"{role.upper()}: {content}\n"
            prompt += f"USER: {message}\nASSISTANT:"
            
            reply = groq_client.generate_response(
                system_prompt=system_prompt,
                user_prompt=prompt,
                max_tokens=500
            ) or "I'm sorry, I encountered an error generating a response."
            
        return jsonify({"reply": reply})
    except Exception as e:
        print(f"[ERROR] Chat failed: {e}")
        return jsonify({"error": "Failed to process chat message"}), 500


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint returning real-time load status"""
    return jsonify({
        "status": "healthy" if model_status["status"] == "ready" else "initializing",
        "models_status": model_status
    })


@app.route('/info', methods=['GET'])
def info():
    """Information endpoint"""
    return jsonify({
        "app": "Ancient Script Recognition System",
        "version": "2.1.0",
        "supported_scripts": [
            "Egyptian Hieroglyphs", 
            "Ancient Greek", 
            "Latin", 
            "Ancient Cuneiform"
        ],
        "features": [
            "Multi-script detection",
            "OCR text extraction", 
            "Historical context generation",
            "Creative story generation",
            "Cuneiform translation (Sumerian/Akkadian → English)"
        ]
    })


# --- Model initialization ---
# When running under gunicorn (or any WSGI server), __name__ != "__main__",
# so we initialize models at module level. The gunicorn --preload flag ensures
# this runs once in the master process before forking workers.
def _auto_initialize():
    """Initialize models when running under a WSGI server (gunicorn, waitress, etc.)"""
    if os.getenv("WERKZEUG_RUN_MAIN") == "true":
        # Flask reloader child process — handled by __main__ block
        return
    print("[INIT] WSGI server detected — initializing models...")
    initialize_models()


if __name__ == "__main__":
    print("[INIT] Starting Ancient Script Recognition System...")
    
    # Start Flask app
    port = int(os.getenv("PORT", 7860))
    debug = os.getenv("DEBUG", "False").lower() == "true"
    
    # Initialize all models (only in child process if debug mode is on to avoid duplicate threads)
    if not debug or os.environ.get("WERKZEUG_RUN_MAIN") == "true":
        initialize_models()
    else:
        print("[INFO] Reloader active. Model initialization deferred to child process.")
        
    print(f"[INFO] Starting server on port {port}")
    app.run(host="0.0.0.0", port=port, debug=debug)
else:
    # Running under gunicorn / WSGI
    _auto_initialize()
