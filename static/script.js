pdfjsLib.GlobalWorkerOptions.workerSrc = 'https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.worker.min.js';

document.addEventListener('DOMContentLoaded', () => {
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const imagePreview = document.getElementById('image-preview');
    const pdfPreview = document.getElementById('pdf-preview');
    const pdfFilename = document.getElementById('pdf-filename');
    const dropContent = document.querySelector('.drop-content');
    const removeBtn = document.getElementById('remove-btn');
    const processBtn = document.getElementById('process-btn');
    const btnText = document.querySelector('.btn-text');
    const loaderContainer = document.querySelector('.loader-container');
    const progressBarBg = document.querySelector('.progress-bar-bg');
    const progressBarFill = document.getElementById('progress-bar-fill');
    const progressText = document.getElementById('progress-text');
    const resultTextarea = document.getElementById('result-text');
    const copyBtn = document.getElementById('copy-btn');

    let currentFile = null;
    let fileType = null;
    let objectUrl = null;

    dropZone.addEventListener('click', (e) => {
        if (e.target !== removeBtn && !removeBtn.contains(e.target)) {
            fileInput.click();
        }
    });

    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, preventDefaults, false);
    });

    function preventDefaults(e) { e.preventDefault(); e.stopPropagation(); }

    ['dragenter', 'dragover'].forEach(eventName => {
        dropZone.addEventListener(eventName, () => dropZone.classList.add('dragover'), false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, () => dropZone.classList.remove('dragover'), false);
    });

    dropZone.addEventListener('drop', (e) => handleFiles(e.dataTransfer.files));
    fileInput.addEventListener('change', function() { handleFiles(this.files); });

    function handleFiles(files) {
        if (files && files.length > 0) {
            const file = files[0];
            
            const isImage = file.type.match('image.*');
            const isPdf = file.type === 'application/pdf';
            
            if (!isImage && !isPdf) {
                alert('Please upload an image (JPG, PNG) or PDF document');
                return;
            }

            currentFile = file;
            fileType = isPdf ? 'pdf' : 'image';
            
            if (objectUrl) URL.revokeObjectURL(objectUrl);
            
            dropContent.classList.add('hidden');
            removeBtn.classList.remove('hidden');
            processBtn.disabled = false;
            
            if (isImage) {
                objectUrl = URL.createObjectURL(file);
                imagePreview.src = objectUrl;
                imagePreview.classList.remove('hidden');
                pdfPreview.classList.add('hidden');
            } else {
                pdfFilename.textContent = file.name;
                imagePreview.classList.add('hidden');
                pdfPreview.classList.remove('hidden');
            }
            
            resultTextarea.value = '';
            copyBtn.disabled = true;
        }
    }

    removeBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        currentFile = null;
        fileType = null;
        fileInput.value = '';
        imagePreview.src = '';
        imagePreview.classList.add('hidden');
        pdfPreview.classList.add('hidden');
        dropContent.classList.remove('hidden');
        removeBtn.classList.add('hidden');
        processBtn.disabled = true;
        resultTextarea.value = '';
        copyBtn.disabled = true;
        if (objectUrl) {
            URL.revokeObjectURL(objectUrl);
            objectUrl = null;
        }
    });

    // Extract text from image using Tesseract Worker
    async function processImage(fileUrl, worker) {
        const ret = await worker.recognize(fileUrl);
        return ret.data.text;
    }

    // Process PDF by rendering each page to canvas then to Tesseract
    async function processPDF(file, worker) {
        progressText.textContent = 'Parsing PDF...';
        
        const arrayBuffer = await file.arrayBuffer();
        const pdf = await pdfjsLib.getDocument(arrayBuffer).promise;
        const totalPages = pdf.numPages;
        let fullText = '';
        
        // We use a high scale ratio for better OCR accuracy (2.0 or 3.0)
        const scale = 2.0;

        for (let pageNum = 1; pageNum <= totalPages; pageNum++) {
            progressText.textContent = `Rendering page ${pageNum} of ${totalPages}...`;
            
            const page = await pdf.getPage(pageNum);
            const viewport = page.getViewport({ scale });
            
            const canvas = document.createElement('canvas');
            const context = canvas.getContext('2d');
            canvas.height = viewport.height;
            canvas.width = viewport.width;
            
            await page.render({
                canvasContext: context,
                viewport: viewport
            }).promise;
            
            progressText.textContent = `Extracting Hebrew (Page ${pageNum}/${totalPages})...`;
            const ret = await worker.recognize(canvas);
            
            fullText += ret.data.text + '\n\n';
            
            // Cleanup to save memory
            canvas.width = 0;
            canvas.height = 0;
        }
        
        return fullText;
    }

    processBtn.addEventListener('click', async () => {
        if (!currentFile) return;

        btnText.classList.add('hidden');
        loaderContainer.classList.remove('hidden');
        progressBarBg.classList.remove('hidden');
        progressBarFill.style.width = '0%';
        progressText.textContent = 'Initializing engine...';
        
        processBtn.disabled = true;
        dropZone.style.pointerEvents = 'none';
        removeBtn.classList.add('hidden');
        resultTextarea.value = '';

        try {
            const worker = await Tesseract.createWorker('heb', 1, {
                logger: m => {
                    // Update progress bar primarily during specific recognition phase
                    if (m.status === 'recognizing text') {
                        if (fileType === 'pdf') {
                            // Leave log messages to the PDF loop logic mostly, but we can animate the bar
                            progressBarFill.style.width = Math.round(m.progress * 100) + '%';
                        } else {
                            progressText.textContent = 'Extracting Hebrew (' + Math.round(m.progress * 100) + '%)...';
                            progressBarFill.style.width = Math.round(m.progress * 100) + '%';
                        }
                    } else if (fileType !== 'pdf') {
                        progressText.textContent = m.status + '...';
                        if (m.progress) progressBarFill.style.width = Math.round(m.progress * 100) + '%';
                    }
                }
            });
            
            let transcribedText = '';
            
            if (fileType === 'pdf') {
                transcribedText = await processPDF(currentFile, worker);
            } else {
                transcribedText = await processImage(objectUrl, worker);
            }
            
            resultTextarea.value = transcribedText || "No text detected in the document.";
            if (transcribedText.trim()) copyBtn.disabled = false;
            
            await worker.terminate();

        } catch (error) {
            console.error('Error during OCR:', error);
            resultTextarea.value = `Error: ${error.message || 'Unknown error occurred while processing the document.'}`;
        } finally {
            btnText.classList.remove('hidden');
            loaderContainer.classList.add('hidden');
            progressBarBg.classList.add('hidden');
            
            processBtn.disabled = false;
            dropZone.style.pointerEvents = 'auto';
            removeBtn.classList.remove('hidden');
        }
    });

    copyBtn.addEventListener('click', () => {
        const text = resultTextarea.value;
        if (!text) return;

        navigator.clipboard.writeText(text).then(() => {
            const originalHTML = copyBtn.innerHTML;
            copyBtn.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"></polyline></svg>';
            copyBtn.style.color = 'var(--success-color)';
            copyBtn.style.borderColor = 'var(--success-color)';
            
            setTimeout(() => {
                copyBtn.innerHTML = originalHTML;
                copyBtn.style.color = '';
                copyBtn.style.borderColor = '';
            }, 2000);
        }).catch(err => {
            console.error('Failed to copy text: ', err);
            alert('Failed to copy text to clipboard');
        });
    });
});
