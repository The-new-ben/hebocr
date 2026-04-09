import os
import io
import tempfile
from pathlib import Path

from flask import Flask, request, jsonify, render_template_string
from flask_cors import CORS
from PIL import Image
import pymupdf  # PyMuPDF

# Surya imports for v0.17 API
from surya.common.surya.schema import TaskNames
from surya.detection import DetectionPredictor
from surya.foundation import FoundationPredictor
from surya.recognition import RecognitionPredictor

app = Flask(__name__)
CORS(app)

# ── Lazy-load Surya models (first request only, cached after) ──────────────
_foundation_predictor = None
_det_predictor = None
_rec_predictor = None

def get_surya_models():
    global _foundation_predictor, _det_predictor, _rec_predictor
    if _rec_predictor is None:
        print("Loading Surya models (first time – this downloads ~5GB of HuggingFace weights if not cached)...")
        _foundation_predictor = FoundationPredictor()
        _det_predictor = DetectionPredictor()
        _rec_predictor = RecognitionPredictor(_foundation_predictor)
        print("Surya models loaded.")
    return _foundation_predictor, _det_predictor, _rec_predictor


def ocr_images(images: list[Image.Image]) -> list[str]:
    """Run Surya OCR on a list of PIL Images, return list of extracted text strings."""
    _, det_predictor, rec_predictor = get_surya_models()

    task_names = [TaskNames.ocr_with_boxes] * len(images)
    highres_flags = [True] * len(images)
    
    print(f"Running Surya OCR on {len(images)} images...")
    predictions_by_image = rec_predictor(
        images,
        task_names=task_names,
        det_predictor=det_predictor,
        highres_images=images,
        math_mode=True,
    )

    page_texts = []
    for pred in predictions_by_image:
        lines = []
        # Support for text_lines based on the schema
        for line in pred.text_lines:
            lines.append(line.text)
        page_texts.append("\n".join(lines))
    return page_texts


def pdf_to_images(pdf_bytes: bytes, dpi: int = 200):
    """Convert every page of a PDF to a list of PIL Images using PyMuPDF."""
    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    images = []
    zoom = dpi / 72.0          # PyMuPDF default DPI is 72
    mat  = pymupdf.Matrix(zoom, zoom)
    for page in doc:
        pix = page.get_pixmap(matrix=mat, colorspace=pymupdf.csRGB)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        images.append(img)
    doc.close()
    return images


# ─── HTML template (served by the backend) ────────────────────────────────
HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Surya OCR Beta by Antigravity</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-primary: #0f172a;
            --bg-secondary: #1e293b;
            --bg-tertiary: #334155;
            --text-primary: #f8fafc;
            --text-secondary: #94a3b8;
            --accent-color: #3b82f6;
            --accent-hover: #2563eb;
            --success-color: #10b981;
            --error-color: #ef4444;
            --border-radius-lg: 16px;
            --border-radius-md: 12px;
            --border-radius-sm: 8px;
            --transition-speed: 0.3s;
        }
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: 'Inter', sans-serif;
            background-color: var(--bg-primary);
            color: var(--text-primary);
            min-height: 100vh;
            display: flex; justify-content: center; align-items: center;
            overflow-x: hidden;
            background-image: 
                radial-gradient(circle at 15% 50%, rgba(59, 130, 246, 0.08) 0%, transparent 50%),
                radial-gradient(circle at 85% 30%, rgba(16, 185, 129, 0.05) 0%, transparent 50%);
        }
        .app-container {
            width: 100%; max-width: 1200px; padding: 2rem;
            display: flex; flex-direction: column; gap: 3rem;
            position: relative; z-index: 1;
        }
        header { text-align: center; display: flex; flex-direction: column; align-items: center; gap: 0.5rem; }
        .logo {
            display: inline-flex; justify-content: center; align-items: center;
            width: 60px; height: 60px; border-radius: var(--border-radius-md);
            background: linear-gradient(135deg, var(--accent-color), #8b5cf6);
            font-size: 1.5rem; font-weight: 700; color: white;
            box-shadow: 0 10px 25px -5px rgba(59, 130, 246, 0.5); letter-spacing: 2px;
        }
        h1 { font-size: 2.5rem; font-weight: 700; background: linear-gradient(to right, #fff, #94a3b8); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
        header p { color: var(--text-secondary); font-size: 1.1rem; max-width: 600px; }
        
        .workspace {
            display: grid; grid-template-columns: 1fr; gap: 2rem;
            background: var(--bg-secondary); padding: 2rem;
            border-radius: var(--border-radius-lg); box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5); border: 1px solid rgba(255, 255, 255, 0.05);
        }
        @media (min-width: 768px) { .workspace { grid-template-columns: 1fr 1fr; } }
        
        .upload-section, .result-section { display: flex; flex-direction: column; gap: 1.5rem; }
        .drop-zone {
            flex-grow: 1; min-height: 300px; border: 2px dashed var(--bg-tertiary);
            border-radius: var(--border-radius-md); display: flex; justify-content: center; align-items: center;
            position: relative; cursor: pointer; transition: all var(--transition-speed) ease; background: rgba(15, 23, 42, 0.4); overflow: hidden;
        }
        .drop-zone:hover, .drop-zone.dragover { border-color: var(--accent-color); background: rgba(59, 130, 246, 0.05); }
        .drop-content { display: flex; flex-direction: column; align-items: center; gap: 1rem; padding: 2rem; text-align: center; pointer-events: none; }
        .upload-icon { width: 48px; height: 48px; color: var(--accent-color); opacity: 0.8; }
        .upload-title { font-weight: 600; font-size: 1.2rem; }
        .upload-subtitle { color: var(--text-secondary); font-size: 0.9rem; }
        .upload-formats { margin-top: 0.5rem; font-size: 0.8rem; color: var(--text-secondary); padding: 0.25rem 0.75rem; background: var(--bg-primary); border-radius: 999px; }
        
        #preview-container { position: absolute; top: 0; left: 0; width: 100%; height: 100%; display: flex; justify-content: center; align-items: center; z-index: 5; background: var(--bg-secondary); }
        #image-preview { max-width: 100%; max-height: 100%; object-fit: contain; padding: 1rem; }
        #pdf-preview-icon { width: 64px; height: 64px; color: #ef4444; margin-bottom: 1rem; }
        
        #remove-btn {
            position: absolute; top: 1rem; right: 1rem; z-index: 10;
            background: rgba(15, 23, 42, 0.7); color: white; border: none; width: 36px; height: 36px;
            border-radius: 50%; display: flex; justify-content: center; align-items: center; cursor: pointer; backdrop-filter: blur(4px);
        }
        #remove-btn:hover { background: var(--error-color); }
        
        .process-btn {
            background: linear-gradient(135deg, var(--accent-color), #60a5fa); color: white; border: none; padding: 1rem 2rem; border-radius: var(--border-radius-md);
            font-size: 1.1rem; font-weight: 600; cursor: pointer; transition: all var(--transition-speed); display: flex; justify-content: center; align-items: center; min-height: 56px;
        }
        .process-btn:hover:not(:disabled) { transform: translateY(-2px); box-shadow: 0 10px 15px -3px rgba(59, 130, 246, 0.5); }
        .process-btn:disabled { background: var(--bg-tertiary); color: var(--text-secondary); cursor: not-allowed; box-shadow: none; }
        
        .result-section { background: rgba(15, 23, 42, 0.4); border-radius: var(--border-radius-md); border: 1px solid var(--bg-tertiary); display: flex; flex-direction: column; }
        .result-header { display: flex; justify-content: space-between; align-items: center; padding: 1rem 1.5rem; background: rgba(255, 255, 255, 0.02); border-bottom: 1px solid var(--bg-tertiary); }
        .result-header h2 { font-size: 1.1rem; font-weight: 500; color: var(--text-secondary); }
        
        .result-textarea {
            width: 100%; min-height: 300px; flex-grow: 1; background: transparent; border: none; color: var(--text-primary); font-size: 1.2rem; line-height: 1.8;
            padding: 1.5rem; resize: none; font-family: inherit; outline: none; direction: rtl;
        }
        .icon-btn { background: transparent; border: 1px solid var(--bg-tertiary); color: var(--text-secondary); width: 36px; height: 36px; border-radius: var(--border-radius-sm); cursor: pointer; display: flex; align-items: center; justify-content: center; }
        .icon-btn:hover { background: var(--bg-tertiary); color: white; }
        
        .hidden { display: none !important; }
        .spinner { width: 24px; height: 24px; border: 3px solid rgba(255,255,255,0.3); border-radius: 50%; border-top-color: white; animation: spin 1s ease-in-out infinite; }
        @keyframes spin { to { transform: rotate(360deg); } }
    </style>
</head>
<body>
    <div class="app-container">
        <header>
            <div class="logo">אבג</div>
            <h1>Surya AI Engine</h1>
            <p>Studio-quality deep learning text analysis for Hebrew PDFs and images, running on a local PyTorch backend.</p>
        </header>

        <main>
            <div class="workspace">
                <div class="upload-section">
                    <div id="drop-zone" class="drop-zone">
                        <input type="file" id="file-input" accept="image/*,application/pdf" hidden>
                        <div class="drop-content" id="drop-content">
                            <svg class="upload-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path><polyline points="17 8 12 3 7 8"></polyline><line x1="12" y1="3" x2="12" y2="15"></line></svg>
                            <span class="upload-title">Drop PDF or Image</span>
                            <span class="upload-formats">Supported: PDF, JPG, PNG</span>
                        </div>
                        <div id="preview-container" class="hidden">
                            <img id="image-preview" class="hidden" />
                            <div id="pdf-preview" class="hidden" style="text-align: center;">
                                <svg id="pdf-preview-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"></path><polyline points="14 2 14 8 20 8"></polyline></svg>
                                <div id="pdf-filename" style="font-weight:bold;"></div>
                            </div>
                        </div>
                        <button id="remove-btn" class="hidden"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M18 6L6 18M6 6l12 12"></path></svg></button>
                    </div>
                    
                    <button id="process-btn" class="process-btn" disabled>
                        <span id="btn-text">Extract Text via Surya</span>
                        <div id="loading-spinner" class="hidden" style="display:flex; align-items:center; gap:10px;">
                            <div class="spinner"></div><span id="loading-text">Uploading & Processing... (Can take a few minutes on first run)</span>
                        </div>
                    </button>
                </div>

                <div class="result-section">
                    <div class="result-header">
                        <h2>Surya OCR Result</h2>
                        <button id="copy-btn" class="icon-btn" disabled><svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="2"><rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path></svg></button>
                    </div>
                    <textarea id="result-text" class="result-textarea" readonly placeholder="Deep learning output will appear here..."></textarea>
                </div>
            </div>
        </main>
    </div>

    <script>
        const dropZone = document.getElementById('drop-zone');
        const fileInput = document.getElementById('file-input');
        const previewContainer = document.getElementById('preview-container');
        const imagePreview = document.getElementById('image-preview');
        const pdfPreview = document.getElementById('pdf-preview');
        const pdfFilename = document.getElementById('pdf-filename');
        const dropContent = document.getElementById('drop-content');
        const removeBtn = document.getElementById('remove-btn');
        const processBtn = document.getElementById('process-btn');
        const btnText = document.getElementById('btn-text');
        const loadingSpinner = document.getElementById('loading-spinner');
        const loadingText = document.getElementById('loading-text');
        const resultTextarea = document.getElementById('result-text');
        const copyBtn = document.getElementById('copy-btn');
        let currentFile = null;

        dropZone.addEventListener('click', (e) => { if (e.target !== removeBtn && !removeBtn.contains(e.target)) fileInput.click(); });
        ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(ev => dropZone.addEventListener(ev, e => { e.preventDefault(); e.stopPropagation(); }));
        ['dragenter', 'dragover'].forEach(ev => dropZone.addEventListener(ev, () => dropZone.classList.add('dragover')));
        ['dragleave', 'drop'].forEach(ev => dropZone.addEventListener(ev, () => dropZone.classList.remove('dragover')));

        dropZone.addEventListener('drop', e => handleFile(e.dataTransfer.files[0]));
        fileInput.addEventListener('change', e => handleFile(e.target.files[0]));

        function handleFile(file) {
            if (!file) return;
            currentFile = file;
            dropContent.classList.add('hidden');
            previewContainer.classList.remove('hidden');
            removeBtn.classList.remove('hidden');
            processBtn.disabled = false;
            
            if (file.type.startsWith('image/')) {
                imagePreview.src = URL.createObjectURL(file);
                imagePreview.classList.remove('hidden');
                pdfPreview.classList.add('hidden');
            } else {
                pdfFilename.textContent = file.name;
                pdfPreview.classList.remove('hidden');
                imagePreview.classList.add('hidden');
            }
        }

        removeBtn.addEventListener('click', (e) => {
            e.stopPropagation();
            currentFile = null;
            fileInput.value = '';
            dropContent.classList.remove('hidden');
            previewContainer.classList.add('hidden');
            removeBtn.classList.add('hidden');
            processBtn.disabled = true;
            resultTextarea.value = '';
        });

        processBtn.addEventListener('click', async () => {
            if (!currentFile) return;
            
            processBtn.disabled = true;
            btnText.classList.add('hidden');
            loadingSpinner.classList.remove('hidden');
            removeBtn.classList.add('hidden');
            resultTextarea.value = '';

            const formData = new FormData();
            formData.append('file', currentFile);

            try {
                const response = await fetch('/upload', { method: 'POST', body: formData });
                const data = await response.json();
                
                if (data.success) {
                    resultTextarea.value = data.text;
                    copyBtn.disabled = false;
                } else {
                    resultTextarea.value = "Error: " + data.error;
                }
            } catch (err) {
                resultTextarea.value = "Network or Server Error: " + err.message;
            } finally {
                processBtn.disabled = false;
                btnText.classList.remove('hidden');
                loadingSpinner.classList.add('hidden');
                removeBtn.classList.remove('hidden');
            }
        });

        copyBtn.addEventListener('click', () => {
            navigator.clipboard.writeText(resultTextarea.value);
            copyBtn.style.color = '#10b981';
            setTimeout(() => copyBtn.style.color = '', 2000);
        });
    </script>
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(HTML)

@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    f = request.files["file"]
    data = f.read()

    try:
        pages = []
        if "pdf" in f.mimetype or f.filename.lower().endswith(".pdf"):
            pages = pdf_to_images(data)
        else:
            pages = [Image.open(io.BytesIO(data)).convert("RGB")]
            
        print(f"File loaded, extracted {len(pages)} page(s) to scan.")
        extracted_pages = ocr_images(pages)
        
        text = "\n\n--- Page break ---\n\n".join(extracted_pages)
        return jsonify({"success": True, "text": text})

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("Starting Surya OCR server on http://localhost:5000")
    app.run(debug=False, port=5000, use_reloader=False)
