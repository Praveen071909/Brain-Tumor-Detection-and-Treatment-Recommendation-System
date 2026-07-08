# NeuroScan AI – Automatic Setup & Run Script
# ══════════════════════════════════════════════

# 1. Install all dependencies
Write-Host "📦 Installing dependencies..." -ForegroundColor Cyan
python -m pip install -r requirements.txt

# 2. Setup Mock Dataset
if (-not (Test-Path "dataset")) {
    Write-Host "🔬 Setting up mock BraTS dataset..." -ForegroundColor Cyan
    python setup_dataset.py
}

# 3. Start high-performance training (5 epochs test run)
Write-Host "🧠 Starting Brain Tumor Segmentation training (Research Pipeline)..." -ForegroundColor Cyan
python -c "from research_pipeline import train_pipeline; train_pipeline(data_dir='dataset', epochs=5, batch_size=4)"

# 4. Launch the Web Dashboard
Write-Host "🌐 Launching NeuroScan AI Web Console..." -ForegroundColor Cyan
python app.py
