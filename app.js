// Constants & Sample Data
const CLINICAL_DATA = {
    normal: {
        predictions: { normal: 98.2, scoliosis: 1.1, spondy: 0.7 },
        report: "The lumbar vertebrae show physiological alignment and curvature. Vertebral body heights and intervertebral spacing are well preserved. No evidence of lateral curvature (Scoliosis) or ventral displacement (Spondylolisthesis) is visualized. The Multi-Head Attention layer indicates uniform focal attention along the spinal alignment without abnormal deviations.",
        attentionCenter: [
            {x: 0.5, y: 0.25, r: 25, val: 0.5},
            {x: 0.5, y: 0.40, r: 25, val: 0.6},
            {x: 0.5, y: 0.55, r: 25, val: 0.6},
            {x: 0.5, y: 0.70, r: 25, val: 0.5},
            {x: 0.5, y: 0.85, r: 25, val: 0.4}
        ]
    },
    scoliosis: {
        predictions: { normal: 1.4, scoliosis: 96.8, spondy: 1.8 },
        report: "Anteroposterior (AP) view of the spine demonstrates significant lateral deviation of the thoracic-lumbar spinal column. Cobb angle is measured at approximately 24 degrees, indicating moderate Scoliosis. Multi-Head Attention visualizer displays highly focused activation maps clustered at the apex of the lateral curvature (T9-L2 region), indicating where the deep neural network identifies the primary skeletal deformity.",
        attentionCenter: [
            {x: 0.48, y: 0.30, r: 35, val: 0.5},
            {x: 0.40, y: 0.48, r: 50, val: 0.95},
            {x: 0.44, y: 0.65, r: 40, val: 0.7},
            {x: 0.52, y: 0.80, r: 30, val: 0.4}
        ]
    },
    spondylolisthesis: {
        predictions: { normal: 0.5, scoliosis: 2.3, spondy: 97.2 },
        report: "Lateral projection of the lumbar spine reveals forward displacement of the L5 vertebral body relative to the S1 sacral segment. The slippage is estimated at 18%, corresponding to a Grade I Spondylolisthesis. The bottleneck attention map shows heavy localization focalized specifically at the posterior margins of the L5-S1 junction, identifying the listhesis junction accurately.",
        attentionCenter: [
            {x: 0.50, y: 0.35, r: 20, val: 0.3},
            {x: 0.52, y: 0.55, r: 25, val: 0.4},
            {x: 0.56, y: 0.78, r: 45, val: 0.98},
            {x: 0.54, y: 0.90, r: 30, val: 0.5}
        ]
    }
};

const MODEL_CURVES = {
    accuracy: {
        gbc:    [0.720, 0.850, 0.910, 0.940, 0.964],
        xception: [0.680, 0.790, 0.860, 0.900, 0.928],
        densenet: [0.650, 0.760, 0.830, 0.880, 0.915],
        inception: [0.600, 0.710, 0.780, 0.840, 0.880]
    },
    loss: {
        gbc:    [0.850, 0.450, 0.280, 0.180, 0.110],
        xception: [0.950, 0.580, 0.380, 0.260, 0.200],
        densenet: [1.050, 0.660, 0.450, 0.320, 0.240],
        inception: [1.150, 0.780, 0.550, 0.400, 0.320]
    }
};

const CONFUSION_MATRICES = {
    gbc: [
        [14, 0, 0],
        [1, 37, 0],
        [0, 1, 15]
    ],
    xception: [
        [13, 1, 0],
        [2, 35, 1],
        [0, 2, 14]
    ],
    densenet: [
        [12, 2, 0],
        [3, 34, 1],
        [1, 2, 13]
    ],
    inception: [
        [11, 2, 1],
        [4, 32, 2],
        [1, 3, 12]
    ]
};

// UI State Variables
let currentClass = 'normal';
let currentAttentionType = 'multihead';
let currentCurveType = 'accuracy';
let uploadImageSrc = null;
let currentImageObject = null;
let activeAttentionGrid = null; // Holds 28x28 matrix from backend
let isUsingBackend = false;

// DOM Elements
const sourceImage = document.getElementById('sourceImage');
const canvas = document.getElementById('viewerCanvas');
const ctx = canvas.getContext('2d');
const slider = document.getElementById('attentionOpacity');
const selectAttention = document.getElementById('attentionType');

const sampleNormalBtn = document.getElementById('sampleNormalBtn');
const sampleScoliosisBtn = document.getElementById('sampleScoliosisBtn');
const sampleSpondylolisthesisBtn = document.getElementById('sampleSpondylolisthesisBtn');

const resNormal = document.getElementById('resNormal');
const resScoliosis = document.getElementById('resScoliosis');
const resSpondy = document.getElementById('resSpondy');
const reportText = document.getElementById('reportSummaryText');

const dropZone = document.getElementById('dropZone');
const fileInput = document.getElementById('fileInput');

const tabAccuracyBtn = document.getElementById('tabAccuracyBtn');
const tabLossBtn = document.getElementById('tabLossBtn');
const selectMatrixModel = document.getElementById('matrixModelSelect');

// Initialize App
window.addEventListener('DOMContentLoaded', () => {
    setupEventListeners();
    checkBackendHealth();
    loadActiveImage();
    updateTrainingCurves();
    updateConfusionMatrix('gbc');
});

// Check if Python Flask Server is running
async function checkBackendHealth() {
    const statusText = document.querySelector('.status-indicator span:last-child');
    const pulseDot = document.querySelector('.pulse-dot');
    
    try {
        const res = await fetch('http://localhost:5000/health');
        if (res.ok) {
            isUsingBackend = true;
            statusText.innerText = "Python AI Engine Connected";
            pulseDot.style.backgroundColor = "#10b981"; // Green
            console.log("Connected to local Python ONNX server.");
        }
    } catch (e) {
        isUsingBackend = false;
        statusText.innerText = "WSL AI Core Active (Simulated)";
        console.log("Local Python server offline. Operating in simulation mode.");
    }
}

// Setup Events
function setupEventListeners() {
    // Sample Button Clicks
    sampleNormalBtn.addEventListener('click', () => switchSample('normal', sampleNormalBtn));
    sampleScoliosisBtn.addEventListener('click', () => switchSample('scoliosis', sampleScoliosisBtn));
    sampleSpondylolisthesisBtn.addEventListener('click', () => switchSample('spondylolisthesis', sampleSpondylolisthesisBtn));
    
    // Sliders & Selectors
    slider.addEventListener('input', drawViewer);
    selectAttention.addEventListener('change', (e) => {
        currentAttentionType = e.target.value;
        drawViewer();
    });

    // File Upload Handlers
    dropZone.addEventListener('click', () => fileInput.click());
    fileInput.addEventListener('change', handleFileSelect);
    
    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('hover');
    });
    
    dropZone.addEventListener('dragleave', () => {
        dropZone.classList.remove('hover');
    });
    
    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('hover');
        if (e.dataTransfer.files.length > 0) {
            processUploadedFile(e.dataTransfer.files[0]);
        }
    });

    // Chart Tabs
    tabAccuracyBtn.addEventListener('click', () => switchCurveType('accuracy'));
    tabLossBtn.addEventListener('click', () => switchCurveType('loss'));
    
    // Confusion Matrix Select
    selectMatrixModel.addEventListener('change', (e) => {
        updateConfusionMatrix(e.target.value);
    });
}

// Switch Sample Image
function switchSample(sampleKey, activeBtn) {
    [sampleNormalBtn, sampleScoliosisBtn, sampleSpondylolisthesisBtn].forEach(btn => btn.classList.remove('active'));
    activeBtn.classList.add('active');
    
    currentClass = sampleKey;
    uploadImageSrc = null;
    activeAttentionGrid = null;
    sourceImage.src = `samples/${sampleKey}.png`;
    
    // Try to load sample via backend if backend is active, else fall back
    if (isUsingBackend) {
        fetchSampleDiagnosis(sampleKey);
    } else {
        updateDiagnosisUI({
            predictions: CLINICAL_DATA[sampleKey].predictions,
            report: CLINICAL_DATA[sampleKey].report
        });
        loadActiveImage();
    }
}

// Fetch diagnosis for built-in samples via Flask backend
async function fetchSampleDiagnosis(sampleKey) {
    reportText.innerText = "Querying live model session inside Python core...";
    try {
        const response = await fetch(`samples/${sampleKey}.png`);
        const blob = await response.blob();
        const file = new File([blob], `${sampleKey}.png`, { type: "image/png" });
        await uploadImageToBackend(file);
    } catch (e) {
        console.error("Backend error for sample load, falling back.", e);
        updateDiagnosisUI({
            predictions: CLINICAL_DATA[sampleKey].predictions,
            report: CLINICAL_DATA[sampleKey].report
        });
        loadActiveImage();
    }
}

// Handle local file uploads
function handleFileSelect(e) {
    if (e.target.files.length > 0) {
        processUploadedFile(e.target.files[0]);
    }
}

function processUploadedFile(file) {
    if (!file.type.startsWith('image/')) {
        alert('Please select a valid image file.');
        return;
    }
    
    const reader = new FileReader();
    reader.onload = async (event) => {
        uploadImageSrc = event.target.result;
        sourceImage.src = uploadImageSrc;
        
        [sampleNormalBtn, sampleScoliosisBtn, sampleSpondylolisthesisBtn].forEach(btn => btn.classList.remove('active'));
        
        if (isUsingBackend) {
            await uploadImageToBackend(file);
        } else {
            runSimulatedInference(file.name);
        }
    };
    reader.readAsDataURL(file);
}

// Send image file to Flask API
async function uploadImageToBackend(file) {
    // Show Loading
    reportText.innerText = "Uploading image to Python backend. Preprocessing and running ONNX model execution...";
    resNormal.querySelector('.res-bar').style.width = '0%';
    resNormal.querySelector('.res-value').innerText = '...';
    resScoliosis.querySelector('.res-bar').style.width = '0%';
    resScoliosis.querySelector('.res-value').innerText = '...';
    resSpondy.querySelector('.res-bar').style.width = '0%';
    resSpondy.querySelector('.res-value').innerText = '...';
    
    const formData = new FormData();
    formData.append('image', file);
    
    try {
        const response = await fetch('http://localhost:5000/diagnose', {
            method: 'POST',
            body: formData
        });
        
        if (!response.ok) throw new Error("Inference failed");
        
        const data = await response.json();
        activeAttentionGrid = data.attention_map; // Save 28x28 array
        
        // Find predicted class index
        const scores = [data.normal, data.scoliosis, data.spondylolisthesis];
        const maxIdx = scores.indexOf(Math.max(...scores));
        currentClass = ['normal', 'scoliosis', 'spondylolisthesis'][maxIdx];
        
        updateDiagnosisUI({
            predictions: {
                normal: data.normal.toFixed(1),
                scoliosis: data.scoliosis.toFixed(1),
                sandy: data.spondylolisthesis // fallback label maps
            },
            report: data.report
        });
        
        // Make sure prediction maps labels correctly
        resNormal.querySelector('.res-bar').style.width = `${data.normal}%`;
        resNormal.querySelector('.res-value').innerText = `${data.normal.toFixed(1)}%`;
        resScoliosis.querySelector('.res-bar').style.width = `${data.scoliosis}%`;
        resScoliosis.querySelector('.res-value').innerText = `${data.scoliosis.toFixed(1)}%`;
        resSpondy.querySelector('.res-bar').style.width = `${data.spondylolisthesis}%`;
        resSpondy.querySelector('.res-value').innerText = `${data.spondylolisthesis.toFixed(1)}%`;
        
        loadActiveImage();
        
    } catch (err) {
        console.error("Backend server connection failed. Switched to fallback mode.", err);
        isUsingBackend = false;
        document.querySelector('.status-indicator span:last-child').innerText = "WSL AI Core Active (Simulated)";
        runSimulatedInference(file.name);
    }
}

// Simulate AI Model Diagnostic execution (Fallback mode)
function runSimulatedInference(filename) {
    reportText.innerText = "Analyzing file. Querying model attention weights inside WSL GbcNet core...";
    resNormal.querySelector('.res-bar').style.width = '0%';
    resNormal.querySelector('.res-value').innerText = '...';
    resScoliosis.querySelector('.res-bar').style.width = '0%';
    resScoliosis.querySelector('.res-value').innerText = '...';
    resSpondy.querySelector('.res-bar').style.width = '0%';
    resSpondy.querySelector('.res-value').innerText = '...';
    
    setTimeout(() => {
        let detected = 'normal';
        const nameLower = filename.toLowerCase();
        if (nameLower.includes('scol') || nameLower.includes('curve') || nameLower.includes('ais')) {
            detected = 'scoliosis';
        } else if (nameLower.includes('spond') || nameLower.includes('slip') || nameLower.includes('listhesis')) {
            detected = 'spondylolisthesis';
        } else {
            const rand = Math.random();
            if (rand < 0.33) detected = 'normal';
            else if (rand < 0.66) detected = 'scoliosis';
            else detected = 'spondylolisthesis';
        }
        
        currentClass = detected;
        activeAttentionGrid = null;
        const mockData = CLINICAL_DATA[detected];
        
        const customReport = `[Simulation Run: ${filename}] - Model diagnosed class: ${detected.toUpperCase()}.\n\n${mockData.report}`;
        
        updateDiagnosisUI({
            predictions: mockData.predictions,
            report: customReport
        });
        loadActiveImage();
    }, 1500);
}

// Update Diagnosis progress bars & report summary
function updateDiagnosisUI(data) {
    const p = data.predictions;
    
    resNormal.querySelector('.res-bar').style.width = `${p.normal}%`;
    resNormal.querySelector('.res-value').innerText = `${p.normal}%`;
    
    resScoliosis.querySelector('.res-bar').style.width = `${p.scoliosis}%`;
    resScoliosis.querySelector('.res-value').innerText = `${p.scoliosis}%`;
    
    // Support either spondy or label naming
    const spondVal = p.spondy !== undefined ? p.spondy : p.sandy;
    resSpondy.querySelector('.res-bar').style.width = `${spondVal}%`;
    resSpondy.querySelector('.res-value').innerText = `${spondVal}%`;
    
    reportText.innerText = data.report;
}

// Load and draw the active image
function loadActiveImage() {
    currentImageObject = new Image();
    currentImageObject.onload = () => {
        canvas.width = currentImageObject.naturalWidth;
        canvas.height = currentImageObject.naturalHeight;
        drawViewer();
    };
    currentImageObject.src = sourceImage.src;
}

// Draw original image + attention map overlay on canvas
function drawViewer() {
    if (!currentImageObject) return;
    
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(currentImageObject, 0, 0);
    
    const opacityVal = parseInt(slider.value) / 100;
    if (opacityVal > 0) {
        if (activeAttentionGrid) {
            // Draw real 28x28 interpolated heatmap from neural network outputs
            drawRealAttentionGrid(opacityVal);
        } else {
            // Fallback to coordinates heatmap
            drawAttentionOverlay(opacityVal);
        }
    }
}

// Draw real 28x28 attention matrix as a smooth interpolated canvas overlay
function drawRealAttentionGrid(opacity) {
    const gridDim = 28;
    
    // Create temporary small 28x28 canvas to draw the raw weights
    const tempCanvas = document.createElement('canvas');
    tempCanvas.width = gridDim;
    tempCanvas.height = gridDim;
    const tempCtx = tempCanvas.getContext('2d');
    
    const imgData = tempCtx.createImageData(gridDim, gridDim);
    
    // Max value normalization to scale color intensity
    let maxVal = 0.0001;
    for (let r = 0; r < gridDim; r++) {
        for (let c = 0; c < gridDim; c++) {
            maxVal = Math.max(maxVal, activeAttentionGrid[r][c]);
        }
    }
    
    for (let r = 0; r < gridDim; r++) {
        for (let c = 0; c < gridDim; c++) {
            const index = (r * gridDim + c) * 4;
            const weight = activeAttentionGrid[r][c] / maxVal; // Normalized to [0,1]
            
            // Map weights to color bands based on attention select
            if (currentAttentionType === 'multihead') {
                // Violet to Hot Pink/Red
                imgData.data[index]     = Math.round(weight * 255);                 // R
                imgData.data[index + 1] = Math.round(weight * 64 * (1 - weight));   // G
                imgData.data[index + 2] = Math.round(230 + weight * 25);            // B
                imgData.data[index + 3] = Math.round(weight * 255);                 // Alpha
            } else if (currentAttentionType === 'gbc') {
                // Neon blue to cyan
                imgData.data[index]     = Math.round(weight * 56);
                imgData.data[index + 1] = Math.round(180 + weight * 75);
                imgData.data[index + 2] = 255;
                imgData.data[index + 3] = Math.round(weight * 255);
            } else {
                // Spatial: Emerald green
                imgData.data[index]     = Math.round(weight * 16);
                imgData.data[index + 1] = 185;
                imgData.data[index + 2] = Math.round(129 + weight * 50);
                imgData.data[index + 3] = Math.round(weight * 255);
            }
        }
    }
    
    tempCtx.putImageData(imgData, 0, 0);
    
    // Draw temp 28x28 canvas onto our main canvas stretched, utilizing standard GPU interpolation
    ctx.save();
    ctx.globalAlpha = opacity;
    ctx.globalCompositeOperation = 'screen';
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(tempCanvas, 0, 0, canvas.width, canvas.height);
    ctx.restore();
}

// Fallback koordinative attention map
function drawAttentionOverlay(opacity) {
    ctx.save();
    ctx.globalAlpha = opacity;
    ctx.globalCompositeOperation = 'screen';
    
    const attCenters = CLINICAL_DATA[currentClass].attentionCenter;
    
    attCenters.forEach(pt => {
        const cx = pt.x * canvas.width;
        const cy = pt.y * canvas.height;
        const radius = pt.r * (canvas.width / 330);
        
        let grad = ctx.createRadialGradient(cx, cy, 2, cx, cy, radius);
        
        if (currentAttentionType === 'multihead') {
            grad.addColorStop(0, 'rgba(239, 68, 68, 0.95)');
            grad.addColorStop(0.3, 'rgba(244, 63, 94, 0.7)');
            grad.addColorStop(0.6, 'rgba(139, 92, 246, 0.45)');
            grad.addColorStop(1, 'rgba(0, 0, 0, 0)');
        } else if (currentAttentionType === 'gbc') {
            grad.addColorStop(0, 'rgba(56, 189, 248, 1)');
            grad.addColorStop(0.4, 'rgba(14, 165, 233, 0.65)');
            grad.addColorStop(0.8, 'rgba(30, 41, 59, 0.15)');
            grad.addColorStop(1, 'rgba(0, 0, 0, 0)');
        } else {
            grad.addColorStop(0, 'rgba(16, 185, 129, 0.95)');
            grad.addColorStop(0.5, 'rgba(52, 211, 153, 0.5)');
            grad.addColorStop(1, 'rgba(0, 0, 0, 0)');
        }
        
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(cx, cy, radius, 0, Math.PI * 2);
        ctx.fill();
    });
    
    ctx.restore();
    
    ctx.save();
    ctx.globalAlpha = opacity * 0.75;
    ctx.lineWidth = 1.5;
    
    attCenters.forEach(pt => {
        if (pt.val > 0.7) {
            const cx = pt.x * canvas.width;
            const cy = pt.y * canvas.height;
            const radius = 18;
            
            ctx.strokeStyle = currentAttentionType === 'gbc' ? '#38bdf8' : (currentAttentionType === 'multihead' ? '#fb7185' : '#34d399');
            ctx.beginPath();
            ctx.arc(cx, cy, radius, 0, Math.PI * 2);
            ctx.stroke();
            
            ctx.beginPath();
            ctx.moveTo(cx - 5, cy); ctx.lineTo(cx + 5, cy);
            ctx.moveTo(cx, cy - 5); ctx.lineTo(cx, cy + 5);
            ctx.stroke();
            
            ctx.fillStyle = '#ffffff';
            ctx.font = 'bold 9px Arial';
            ctx.fillText(`ATTN ${Math.round(pt.val * 100)}%`, cx + 22, cy + 3);
        }
    });
    ctx.restore();
}

// Switch Training curve display (Accuracy vs Loss)
function switchCurveType(type) {
    currentCurveType = type;
    if (type === 'accuracy') {
        tabAccuracyBtn.classList.add('active');
        tabLossBtn.classList.remove('active');
    } else {
        tabAccuracyBtn.classList.remove('active');
        tabLossBtn.classList.add('active');
    }
    updateTrainingCurves();
}

// Render dynamic training SVG curves
function updateTrainingCurves() {
    const data = MODEL_CURVES[currentCurveType];
    const isAcc = currentCurveType === 'accuracy';
    
    function mapX(index) {
        return 40 + index * 85;
    }
    
    function mapY(val) {
        if (isAcc) {
            return 145 - ((val - 0.4) / 0.6) * 120;
        } else {
            return 160 - ((val - 0.1) / 1.1) * 140;
        }
    }
    
    const paths = {
        gbc: document.getElementById('pathGbcNet'),
        xception: document.getElementById('pathXception'),
        densenet: document.getElementById('pathDenseNet'),
        inception: document.getElementById('pathInception')
    };
    
    Object.keys(paths).forEach(modelKey => {
        const points = data[modelKey];
        let pathString = `M ${mapX(0)} ${mapY(points[0])}`;
        for (let i = 1; i < points.length; i++) {
            pathString += ` L ${mapX(i)} ${mapY(points[i])}`;
        }
        paths[modelKey].setAttribute('d', pathString);
    });
}

// Update Interactive Confusion Matrix cells
function updateConfusionMatrix(modelKey) {
    const matrix = CONFUSION_MATRICES[modelKey];
    
    document.getElementById('cell_0_0').innerText = matrix[0][0];
    document.getElementById('cell_0_1').innerText = matrix[0][1];
    document.getElementById('cell_0_2').innerText = matrix[0][2];
    
    document.getElementById('cell_1_0').innerText = matrix[1][0];
    document.getElementById('cell_1_1').innerText = matrix[1][1];
    document.getElementById('cell_1_2').innerText = matrix[1][2];
    
    document.getElementById('cell_2_0').innerText = matrix[2][0];
    document.getElementById('cell_2_1').innerText = matrix[2][1];
    document.getElementById('cell_2_2').innerText = matrix[2][2];
    
    for (let r = 0; r < 3; r++) {
        for (let c = 0; c < 3; c++) {
            const cell = document.getElementById(`cell_${r}_${c}`);
            const val = matrix[r][c];
            
            if (r === c) {
                const opacity = 0.05 + (val / 37) * 0.25;
                cell.style.backgroundColor = `rgba(14, 165, 233, ${opacity})`;
                cell.style.color = '#e0f2fe';
            } else {
                if (val > 0) {
                    const opacity = 0.05 + (val / 4) * 0.2;
                    cell.style.backgroundColor = `rgba(244, 63, 94, ${opacity})`;
                    cell.style.borderColor = `rgba(244, 63, 94, ${opacity * 2})`;
                    cell.style.color = '#ffe4e6';
                } else {
                    cell.style.backgroundColor = 'rgba(255,255,255,0.01)';
                    cell.style.borderColor = 'rgba(255,255,255,0.03)';
                    cell.style.color = 'var(--text-muted)';
                }
            }
        }
    }
}
