#!/bin/bash
# Iraqi Law Chatbot - Deployment Script for law.hs-rp.com
# Run this script on your VPS after uploading the project

set -e

echo "=========================================="
echo "  Iraqi Law Chatbot - Deployment Script"
echo "  Developed by Algones"
echo "=========================================="

# Configuration
API_PORT=8002
FRONTEND_PORT=8502
PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"

echo ""
echo "[1/6] Checking Docker installation..."
if ! command -v docker &> /dev/null; then
    echo "Installing Docker..."
    curl -fsSL https://get.docker.com | sh
    sudo usermod -aG docker $USER
    echo "Docker installed. Please logout and login, then run this script again."
    exit 1
fi
echo "✓ Docker is installed"

echo ""
echo "[2/6] Stopping any existing containers..."
docker stop iraqi-law-api iraqi-law-frontend 2>/dev/null || true
docker rm iraqi-law-api iraqi-law-frontend 2>/dev/null || true

echo ""
echo "[3/6] Building Docker image..."
cd "$PROJECT_DIR"
docker build -t iraqi-law-chatbot:latest .

echo ""
echo "[4/6] Starting API server on port $API_PORT..."
docker run -d \
    --name iraqi-law-api \
    --restart unless-stopped \
    -p $API_PORT:8000 \
    -v "$PROJECT_DIR/data:/app/data" \
    -e PYTHONPATH=/app \
    iraqi-law-chatbot:latest \
    uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --workers 2

echo ""
echo "[5/6] Starting Frontend on port $FRONTEND_PORT..."
docker run -d \
    --name iraqi-law-frontend \
    --restart unless-stopped \
    -p $FRONTEND_PORT:8501 \
    -e API_BASE_URL=http://$(hostname -I | awk '{print $1}'):$API_PORT \
    iraqi-law-chatbot:latest \
    streamlit run frontend/app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true

echo ""
echo "[6/6] Configuring Nginx..."
if [ -f "/etc/nginx/sites-available/default" ]; then
    sudo cp "$PROJECT_DIR/nginx/law.hs-rp.com.conf" /etc/nginx/sites-available/law.hs-rp.com
    sudo ln -sf /etc/nginx/sites-available/law.hs-rp.com /etc/nginx/sites-enabled/
    sudo nginx -t && sudo systemctl reload nginx
    echo "✓ Nginx configured"
else
    echo "⚠ Nginx not found. Please manually configure nginx with:"
    echo "   $PROJECT_DIR/nginx/law.hs-rp.com.conf"
fi

echo ""
echo "=========================================="
echo "  Deployment Complete!"
echo "=========================================="
echo ""
echo "Services running:"
echo "  API:      http://localhost:$API_PORT"
echo "  Frontend: http://localhost:$FRONTEND_PORT"
echo "  Website:  http://law.hs-rp.com"
echo ""
echo "Useful commands:"
echo "  View API logs:      docker logs -f iraqi-law-api"
echo "  View Frontend logs: docker logs -f iraqi-law-frontend"
echo "  Restart services:   docker restart iraqi-law-api iraqi-law-frontend"
echo ""
echo "Next step: Ingest documents with:"
echo "  docker exec iraqi-law-api python scripts/ingest_documents.py --source /app/data/raw --use-memory-store"
echo ""
