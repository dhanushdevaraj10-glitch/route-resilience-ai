const uploadBox = document.getElementById('uploadBox');
const imageInput = document.getElementById('imageInput');
const statusBadge = document.getElementById('statusBadge');
const placeholderText = document.getElementById('placeholderText');
const maskImage = document.getElementById('maskImage');
const overlayCanvas = document.getElementById('overlayCanvas');
const ctx = overlayCanvas.getContext('2d');
const nodeList = document.getElementById('nodeList');

// Use relative path for production so it works on any domain
const API_BASE = '';

// Handle Upload Box Clicks
uploadBox.addEventListener('click', () => {
    imageInput.click();
});

// Handle Drag & Drop
uploadBox.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadBox.style.borderColor = 'var(--accent-primary)';
    uploadBox.style.backgroundColor = 'rgba(102, 252, 241, 0.1)';
});

uploadBox.addEventListener('dragleave', () => {
    uploadBox.style.borderColor = 'var(--accent-secondary)';
    uploadBox.style.backgroundColor = 'transparent';
});

uploadBox.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadBox.style.borderColor = 'var(--accent-secondary)';
    uploadBox.style.backgroundColor = 'transparent';
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
        handleFile(e.dataTransfer.files[0]);
    }
});

// Handle File Input Change
imageInput.addEventListener('change', (e) => {
    if (e.target.files && e.target.files[0]) {
        handleFile(e.target.files[0]);
    }
});

async function handleFile(file) {
    if (!file.type.startsWith('image/')) {
        alert('Please upload a valid image file (PNG/JPEG).');
        return;
    }

    setStatus('processing', 'Processing Image...');
    
    const formData = new FormData();
    formData.append('file', file);

    try {
        const response = await fetch(`${API_BASE}/ingest`, {
            method: 'POST',
            body: formData
        });

        if (!response.ok) {
            throw new Error(`API Error: ${response.statusText}`);
        }

        // Wait a small moment to let the server update its global state
        setTimeout(fetchResilienceData, 500);

    } catch (error) {
        console.error('Upload Error:', error);
        setStatus('error', 'Upload Failed');
        alert('Failed to process image. Ensure the Python API is running on port 8080.');
    }
}

async function fetchResilienceData() {
    try {
        const response = await fetch(`${API_BASE}/resilience`);
        const data = await response.json();

        if (data.status === 'success') {
            setStatus('success', 'Analysis Complete');
            renderDashboard(data);
        } else {
            setStatus('error', 'No Data Available');
        }
    } catch (error) {
        console.error('Fetch Error:', error);
        setStatus('error', 'Connection Error');
    }
}

function renderDashboard(data) {
    // 1. Hide Placeholder
    placeholderText.style.display = 'none';

    // 2. Load Base64 Mask
    maskImage.src = data.mask_base64;
    maskImage.style.display = 'block';

    maskImage.onload = () => {
        // 3. Setup Canvas Size to match the displayed image size
        overlayCanvas.width = maskImage.clientWidth;
        overlayCanvas.height = maskImage.clientHeight;
        
        // Calculate scale ratios (image intrinsic size vs displayed size)
        const scaleX = maskImage.clientWidth / maskImage.naturalWidth;
        const scaleY = maskImage.clientHeight / maskImage.naturalHeight;

        ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);

        // 4. Draw Graph Edges
        ctx.strokeStyle = 'rgba(102, 252, 241, 0.4)'; // Cyan edges
        ctx.lineWidth = 1;
        
        // Build a node lookup dictionary for edges
        const nodeMap = {};
        data.graph.nodes.forEach(n => {
            nodeMap[n.id] = n;
        });

        data.graph.edges.forEach(edge => {
            const u = nodeMap[edge.source];
            const v = nodeMap[edge.target];
            if (u && v) {
                ctx.beginPath();
                ctx.moveTo(u.x * scaleX, u.y * scaleY);
                ctx.lineTo(v.x * scaleX, v.y * scaleY);
                ctx.stroke();
            }
        });

        // 5. Draw Critical Nodes
        ctx.fillStyle = 'rgba(255, 75, 75, 0.8)'; // Red warning circles
        data.top_critical_nodes.forEach(node => {
            ctx.beginPath();
            // Size based on score, max radius 15, min 5
            const radius = Math.max(5, Math.min(15, node.score * 100));
            ctx.arc(node.x * scaleX, node.y * scaleY, radius, 0, 2 * Math.PI);
            ctx.fill();
            
            // Draw a halo ring
            ctx.strokeStyle = 'rgba(255, 75, 75, 0.4)';
            ctx.lineWidth = 2;
            ctx.beginPath();
            ctx.arc(node.x * scaleX, node.y * scaleY, radius + 4, 0, 2 * Math.PI);
            ctx.stroke();
        });

        // 6. Update Sidebar List
        updateSidebar(data.top_critical_nodes);
    };
}

function updateSidebar(nodes) {
    nodeList.innerHTML = '';
    if (nodes.length === 0) {
        nodeList.innerHTML = '<li class="empty-state">No critical nodes found.</li>';
        return;
    }

    nodes.forEach((node, index) => {
        const li = document.createElement('li');
        li.className = 'node-item';
        // Add a slight delay to animation
        li.style.animationDelay = `${index * 0.05}s`;
        
        li.innerHTML = `
            <div class="node-info">
                <span class="node-id">Junction ${node.x}, ${node.y}</span>
                <span style="color: #888">Betweenness Centrality</span>
            </div>
            <div class="node-score">${(node.score).toFixed(4)}</div>
        `;
        nodeList.appendChild(li);
    });
}

function setStatus(type, text) {
    statusBadge.textContent = text;
    statusBadge.className = 'status-badge'; // reset
    if (type) {
        statusBadge.classList.add(type);
    }
}
