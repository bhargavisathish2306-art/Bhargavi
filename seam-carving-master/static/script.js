/* -------------------------------------------------------------------------- */
/*  Seam Studio — High-Performance Client Logic & Interactive Canvas          */
/* -------------------------------------------------------------------------- */

document.addEventListener('DOMContentLoaded', () => {
    // --- State Variables ---
    let currentImage = null; // HTMLImageElement
    let currentImageBase64 = null;
    let originalWidth = 0;
    let originalHeight = 0;

    let activeMode = 'resize'; // 'resize', 'protect', 'object_removal', 'energy'
    let brushType = 'protect'; // 'protect', 'remove', 'eraser'
    let brushSize = 30;
    let isDrawing = false;
    let lastX = 0;
    let lastY = 0;

    let resultImageBase64 = null;

    // --- DOM Elements ---
    const dropzone = document.getElementById('dropzone');
    const imageInput = document.getElementById('imageInput');

    const canvasContainer = document.getElementById('canvasContainer');
    const imageCanvas = document.getElementById('imageCanvas');
    const maskCanvas = document.getElementById('maskCanvas');
    const cursorCanvas = document.getElementById('cursorCanvas');

    const imgCtx = imageCanvas.getContext('2d');
    const maskCtx = maskCanvas.getContext('2d');
    const cursorCtx = cursorCanvas.getContext('2d');

    const presetsBar = document.getElementById('presetsBar');
    const presetChips = document.getElementById('presetChips');

    // Controls
    const modeTabs = document.querySelectorAll('.mode-tab');
    const dimensionsSection = document.getElementById('dimensionsSection');
    const brushSection = document.getElementById('brushSection');
    const brushModeBadge = document.getElementById('brushModeBadge');

    const widthSlider = document.getElementById('widthSlider');
    const heightSlider = document.getElementById('heightSlider');
    const widthValue = document.getElementById('widthValue');
    const heightValue = document.getElementById('heightValue');
    const widthPct = document.getElementById('widthPct');
    const heightPct = document.getElementById('heightPct');
    const aspectRatioLabel = document.getElementById('aspectRatioLabel');

    const brushSizeSlider = document.getElementById('brushSizeSlider');
    const brushSizeValue = document.getElementById('brushSizeValue');
    const btnBrushProtect = document.getElementById('btnBrushProtect');
    const btnBrushRemove = document.getElementById('btnBrushRemove');
    const btnBrushEraser = document.getElementById('btnBrushEraser');
    const btnClearMask = document.getElementById('btnClearMask');

    const btnRun = document.getElementById('btnRun');
    const btnRunText = document.getElementById('btnRunText');
    const statusMsg = document.getElementById('statusMsg');

    // Viewport Modes
    const viewModeBtns = document.querySelectorAll('.view-mode-btn');
    const comparisonContainer = document.getElementById('comparisonContainer');
    const compBeforeImg = document.getElementById('compBeforeImg');
    const compAfterImg = document.getElementById('compAfterImg');
    const compAfterWrapper = document.getElementById('compAfterWrapper');
    const compHandle = document.getElementById('compHandle');
    
    const energyViewContainer = document.getElementById('energyViewContainer');
    const energyHeatmapImg = document.getElementById('energyHeatmapImg');
    const seamOverlayImg = document.getElementById('seamOverlayImg');

    const processingOverlay = document.getElementById('processingOverlay');
    const processingText = document.getElementById('processingText');

    // Inspector
    const metricOrigDim = document.getElementById('metricOrigDim');
    const metricTargetDim = document.getElementById('metricTargetDim');
    const metricSeamsCount = document.getElementById('metricSeamsCount');
    const metricTime = document.getElementById('metricTime');
    const resultImgThumb = document.getElementById('resultImgThumb');
    const resultThumbBox = document.getElementById('resultThumbBox');
    const resultStatusChip = document.getElementById('resultStatusChip');
    const btnDownloadResult = document.getElementById('btnDownloadResult');

    // --- Initialize ---
    loadPresets();
    setupEventListeners();

    // --- Presets Loader ---
    async function loadPresets() {
        try {
            const res = await fetch('/api/presets');
            const presets = await res.json();
            presetChips.innerHTML = '';
            
            presets.forEach(p => {
                const chip = document.createElement('div');
                chip.className = 'preset-chip';
                chip.innerHTML = `<span>🖼️</span> <span>${p.name}</span>`;
                chip.addEventListener('click', () => loadPresetImage(p.image));
                presetChips.appendChild(chip);
            });
        } catch (e) {
            console.warn('Could not load presets:', e);
        }
    }

    function loadPresetImage(base64Data) {
        const img = new Image();
        img.onload = () => {
            currentImage = img;
            currentImageBase64 = base64Data;
            originalWidth = img.naturalWidth;
            originalHeight = img.naturalHeight;
            setupCanvasStudio();
        };
        img.src = base64Data;
    }

    // --- Image File Upload ---
    function handleFileSelect(file) {
        if (!file || !file.type.startsWith('image/')) return;
        const reader = new FileReader();
        reader.onload = (e) => {
            loadPresetImage(e.target.result);
        };
        reader.readAsDataURL(file);
    }

    // --- Canvas Setup ---
    function setupCanvasStudio() {
        dropzone.style.display = 'none';
        canvasContainer.style.display = 'inline-block';

        // Limit canvas display size max width to viewport width
        let dispW = originalWidth;
        let dispH = originalHeight;
        const maxW = Math.min(800, window.innerWidth - 680);
        if (dispW > maxW) {
            dispH = Math.round((maxW / dispW) * dispH);
            dispW = maxW;
        }

        imageCanvas.width = originalWidth;
        imageCanvas.height = originalHeight;
        imageCanvas.style.width = `${dispW}px`;
        imageCanvas.style.height = `${dispH}px`;

        maskCanvas.width = originalWidth;
        maskCanvas.height = originalHeight;
        maskCanvas.style.width = `${dispW}px`;
        maskCanvas.style.height = `${dispH}px`;

        cursorCanvas.width = originalWidth;
        cursorCanvas.height = originalHeight;
        cursorCanvas.style.width = `${dispW}px`;
        cursorCanvas.style.height = `${dispH}px`;

        // Render image onto imageCanvas
        imgCtx.clearRect(0, 0, originalWidth, originalHeight);
        imgCtx.drawImage(currentImage, 0, 0);

        // Reset mask canvas
        clearMask();

        // Update Slider ranges
        widthSlider.min = Math.round(originalWidth * 0.2);
        widthSlider.max = Math.round(originalWidth * 1.5);
        widthSlider.value = originalWidth;

        heightSlider.min = Math.round(originalHeight * 0.2);
        heightSlider.max = Math.round(originalHeight * 1.5);
        heightSlider.value = originalHeight;

        updateDimensionLabels();

        // Set comparison before image
        compBeforeImg.src = currentImageBase64;
        
        // Reset inspector
        metricOrigDim.textContent = `${originalWidth} x ${originalHeight}`;
        metricTargetDim.textContent = `${originalWidth} x ${originalHeight}`;
        metricSeamsCount.textContent = '0';
        metricTime.textContent = '0s';
        
        // Fetch energy map preview
        fetchEnergyPreview();
    }

    function clearMask() {
        maskCtx.clearRect(0, 0, maskCanvas.width, maskCanvas.height);
    }

    function updateDimensionLabels() {
        const tw = parseInt(widthSlider.value);
        const th = parseInt(heightSlider.value);
        widthValue.textContent = tw;
        heightValue.textContent = th;
        
        const wpct = Math.round((tw / originalWidth) * 100);
        const hpct = Math.round((th / originalHeight) * 100);
        widthPct.textContent = wpct;
        heightPct.textContent = hpct;

        aspectRatioLabel.textContent = `Original: ${originalWidth} x ${originalHeight}`;
        metricTargetDim.textContent = `${tw} x ${th}`;
    }

    // --- Mask Painting Engine ---
    function getCanvasCoordinates(e) {
        const rect = cursorCanvas.getBoundingClientRect();
        const scaleX = originalWidth / rect.width;
        const scaleY = originalHeight / rect.height;

        let clientX = e.clientX;
        let clientY = e.clientY;
        if (e.touches && e.touches.length > 0) {
            clientX = e.touches[0].clientX;
            clientY = e.touches[0].clientY;
        }

        return {
            x: (clientX - rect.left) * scaleX,
            y: (clientY - rect.top) * scaleY
        };
    }

    function drawCursor(x, y) {
        cursorCtx.clearRect(0, 0, cursorCanvas.width, cursorCanvas.height);
        if (activeMode !== 'protect' && activeMode !== 'object_removal') return;

        cursorCtx.beginPath();
        cursorCtx.arc(x, y, brushSize / 2, 0, Math.PI * 2);
        cursorCtx.strokeStyle = brushType === 'protect' ? '#10b981' : (brushType === 'remove' ? '#ef4444' : '#ffffff');
        cursorCtx.lineWidth = 2;
        cursorCtx.stroke();
    }

    function paintMaskDot(x, y) {
        maskCtx.beginPath();
        maskCtx.arc(x, y, brushSize / 2, 0, Math.PI * 2);
        
        if (brushType === 'eraser') {
            maskCtx.globalCompositeOperation = 'destination-out';
            maskCtx.fill();
            maskCtx.globalCompositeOperation = 'source-over';
        } else if (brushType === 'protect') {
            maskCtx.fillStyle = '#10b981';
            maskCtx.fill();
        } else if (brushType === 'remove') {
            maskCtx.fillStyle = '#ef4444';
            maskCtx.fill();
        }
    }

    function paintMaskLine(x1, y1, x2, y2) {
        maskCtx.beginPath();
        maskCtx.moveTo(x1, y1);
        maskCtx.lineTo(x2, y2);
        maskCtx.lineWidth = brushSize;
        maskCtx.lineCap = 'round';
        maskCtx.lineJoin = 'round';
        
        if (brushType === 'eraser') {
            maskCtx.globalCompositeOperation = 'destination-out';
            maskCtx.stroke();
            maskCtx.globalCompositeOperation = 'source-over';
        } else if (brushType === 'protect') {
            maskCtx.strokeStyle = '#10b981';
            maskCtx.stroke();
        } else if (brushType === 'remove') {
            maskCtx.strokeStyle = '#ef4444';
            maskCtx.stroke();
        }
    }

    // --- Mode Tab Switching ---
    function setMode(mode) {
        activeMode = mode;
        modeTabs.forEach(tab => {
            tab.classList.toggle('active', tab.dataset.mode === mode);
        });

        if (mode === 'resize') {
            dimensionsSection.style.display = 'flex';
            brushSection.style.display = 'none';
        } else if (mode === 'protect') {
            dimensionsSection.style.display = 'flex';
            brushSection.style.display = 'flex';
            brushModeBadge.textContent = 'Protect Mode';
            setBrushType('protect');
        } else if (mode === 'object_removal') {
            dimensionsSection.style.display = 'none';
            brushSection.style.display = 'flex';
            brushModeBadge.textContent = 'Object Removal';
            setBrushType('remove');
        } else if (mode === 'energy') {
            dimensionsSection.style.display = 'flex';
            brushSection.style.display = 'none';
            setViewMode('energy');
            fetchEnergyPreview();
        }
    }

    function setBrushType(type) {
        brushType = type;
        btnBrushProtect.classList.toggle('active', type === 'protect');
        btnBrushRemove.classList.toggle('active', type === 'remove');
        btnBrushEraser.classList.toggle('active', type === 'eraser');
    }

    function setViewMode(view) {
        viewModeBtns.forEach(btn => btn.classList.toggle('active', btn.dataset.view === view));
        
        canvasContainer.style.display = view === 'editor' ? 'inline-block' : 'none';
        comparisonContainer.style.display = view === 'comparison' ? 'block' : 'none';
        energyViewContainer.style.display = view === 'energy' ? 'grid' : 'none';
        dropzone.style.display = (currentImage === null) ? 'block' : 'none';

        if (view === 'comparison') {
            setupComparisonSlider();
        }
    }

    // --- Split Comparison Slider ---
    function setupComparisonSlider() {
        if (!currentImage) return;
        const rect = comparisonContainer.getBoundingClientRect();
        let splitPct = 50;

        function updateSplit(x) {
            const relX = Math.max(0, Math.min(x - rect.left, rect.width));
            splitPct = (relX / rect.width) * 100;
            compAfterWrapper.style.width = `${splitPct}%`;
            compHandle.style.left = `${splitPct}%`;
        }

        let dragging = false;
        compHandle.onmousedown = () => { dragging = true; };
        window.onmouseup = () => { dragging = false; };
        window.onmousemove = (e) => {
            if (dragging) updateSplit(e.clientX);
        };
    }

    // --- API Calls ---
    async function fetchEnergyPreview() {
        if (!currentImageBase64) return;
        try {
            const maskBase64 = getMaskBase64();
            const res = await fetch('/api/energy', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    image: currentImageBase64,
                    mask: maskBase64,
                    is_object: activeMode === 'object_removal',
                    is_protect: activeMode === 'protect'
                })
            });
            const data = await res.json();
            if (data.energy_map) {
                energyHeatmapImg.src = data.energy_map;
                seamOverlayImg.src = data.seam_overlay;
            }
        } catch (e) {
            console.error('Energy map fetch error:', e);
        }
    }

    function getMaskBase64() {
        // Convert any non-transparent painted pixel into binary white (255) on black (0) for backend OpenCV mask
        const tempCanvas = document.createElement('canvas');
        tempCanvas.width = originalWidth;
        tempCanvas.height = originalHeight;
        const tempCtx = tempCanvas.getContext('2d');
        
        // Fill black background
        tempCtx.fillStyle = '#000000';
        tempCtx.fillRect(0, 0, originalWidth, originalHeight);

        // Get pixels from maskCanvas
        const maskData = maskCtx.getImageData(0, 0, originalWidth, originalHeight);
        const binaryData = tempCtx.createImageData(originalWidth, originalHeight);
        
        for (let i = 0; i < maskData.data.length; i += 4) {
            const alpha = maskData.data[i + 3];
            if (alpha > 10) {
                binaryData.data[i] = 255;     // R
                binaryData.data[i + 1] = 255; // G
                binaryData.data[i + 2] = 255; // B
                binaryData.data[i + 3] = 255; // Alpha
            } else {
                binaryData.data[i] = 0;
                binaryData.data[i + 1] = 0;
                binaryData.data[i + 2] = 0;
                binaryData.data[i + 3] = 255;
            }
        }
        tempCtx.putImageData(binaryData, 0, 0);
        return tempCanvas.toDataURL('image/png');
    }

    async function runSeamCarving() {
        if (!currentImageBase64) return;

        processingOverlay.style.display = 'flex';
        statusMsg.textContent = 'Processing...';

        const tw = parseInt(widthSlider.value);
        const th = parseInt(heightSlider.value);
        const maskBase64 = getMaskBase64();

        try {
            const res = await fetch('/api/process', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    image: currentImageBase64,
                    mode: activeMode,
                    target_width: tw,
                    target_height: th,
                    mask: maskBase64
                })
            });

            const data = await res.json();
            processingOverlay.style.display = 'none';

            if (data.success) {
                resultImageBase64 = data.result_image;
                
                // Update inspector
                resultImgThumb.src = resultImageBase64;
                resultImgThumb.style.display = 'block';
                document.querySelector('.empty-thumb-placeholder').style.display = 'none';
                resultStatusChip.textContent = 'Success';
                resultStatusChip.className = 'status-chip success';

                metricOrigDim.textContent = `${data.original_size[0]} x ${data.original_size[1]}`;
                metricTargetDim.textContent = `${data.result_size[0]} x ${data.result_size[1]}`;
                
                const seamsCount = Math.abs(data.delta_width) + Math.abs(data.delta_height);
                metricSeamsCount.textContent = seamsCount;
                metricTime.textContent = data.execution_time;

                compAfterImg.src = resultImageBase64;
                energyHeatmapImg.src = data.energy_map;
                seamOverlayImg.src = data.seam_overlay;

                btnDownloadResult.disabled = false;
                statusMsg.textContent = `Done in ${data.execution_time}`;
            } else {
                alert('Seam carving failed: ' + (data.error || 'Unknown error'));
                statusMsg.textContent = 'Error';
            }
        } catch (e) {
            processingOverlay.style.display = 'none';
            alert('Request failed: ' + e.message);
            statusMsg.textContent = 'Error';
        }
    }

    // --- Event Listeners Setup ---
    function setupEventListeners() {
        // Drag & Drop
        dropzone.addEventListener('click', () => imageInput.click());
        dropzone.addEventListener('dragover', (e) => e.preventDefault());
        dropzone.addEventListener('drop', (e) => {
            e.preventDefault();
            if (e.dataTransfer.files.length > 0) {
                handleFileSelect(e.dataTransfer.files[0]);
            }
        });

        imageInput.addEventListener('change', (e) => {
            if (e.target.files.length > 0) handleFileSelect(e.target.files[0]);
        });

        // Mode Tabs
        modeTabs.forEach(tab => {
            tab.addEventListener('click', () => setMode(tab.dataset.mode));
        });

        // View Mode Selector
        viewModeBtns.forEach(btn => {
            btn.addEventListener('click', () => setViewMode(btn.dataset.view));
        });

        // Sliders
        widthSlider.addEventListener('input', updateDimensionLabels);
        heightSlider.addEventListener('input', updateDimensionLabels);

        // Quick Preset Buttons
        document.querySelectorAll('.chip-btn').forEach(btn => {
            btn.addEventListener('click', () => {
                const pct = parseFloat(btn.dataset.pct);
                widthSlider.value = Math.round(originalWidth * pct);
                updateDimensionLabels();
            });
        });

        // Brush controls
        brushSizeSlider.addEventListener('input', (e) => {
            brushSize = parseInt(e.target.value);
            brushSizeValue.textContent = brushSize;
        });

        btnBrushProtect.addEventListener('click', () => setBrushType('protect'));
        btnBrushRemove.addEventListener('click', () => setBrushType('remove'));
        btnBrushEraser.addEventListener('click', () => setBrushType('eraser'));
        btnClearMask.addEventListener('click', clearMask);

        // Canvas Drawing Listeners on cursorCanvas
        cursorCanvas.addEventListener('mousedown', (e) => {
            isDrawing = true;
            const pos = getCanvasCoordinates(e);
            lastX = pos.x;
            lastY = pos.y;
            paintMaskDot(pos.x, pos.y);
        });

        cursorCanvas.addEventListener('mousemove', (e) => {
            const pos = getCanvasCoordinates(e);
            drawCursor(pos.x, pos.y);
            if (isDrawing) {
                paintMaskLine(lastX, lastY, pos.x, pos.y);
                lastX = pos.x;
                lastY = pos.y;
            }
        });

        window.addEventListener('mouseup', () => { isDrawing = false; });
        cursorCanvas.addEventListener('mouseleave', () => {
            cursorCtx.clearRect(0, 0, cursorCanvas.width, cursorCanvas.height);
        });

        // Touch support
        cursorCanvas.addEventListener('touchstart', (e) => {
            e.preventDefault();
            isDrawing = true;
            const pos = getCanvasCoordinates(e);
            lastX = pos.x;
            lastY = pos.y;
            paintMaskDot(pos.x, pos.y);
        });

        cursorCanvas.addEventListener('touchmove', (e) => {
            e.preventDefault();
            const pos = getCanvasCoordinates(e);
            drawCursor(pos.x, pos.y);
            if (isDrawing) {
                paintMaskLine(lastX, lastY, pos.x, pos.y);
                lastX = pos.x;
                lastY = pos.y;
            }
        });

        cursorCanvas.addEventListener('touchend', () => { isDrawing = false; });

        // Action Run Button
        btnRun.addEventListener('click', runSeamCarving);

        // Download Action
        btnDownloadResult.addEventListener('click', () => {
            if (!resultImageBase64) return;
            const a = document.createElement('a');
            a.href = resultImageBase64;
            a.download = `seam_carved_result_${Date.now()}.png`;
            a.click();
        });
    }
});
