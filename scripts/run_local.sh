#!/bin/bash
# Run Iraqi Law Chatbot locally (without Docker)

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}========================================${NC}"
echo -e "${GREEN}  Iraqi Law AI Chatbot - Local Setup   ${NC}"
echo -e "${GREEN}========================================${NC}"

# Check Python version
PYTHON_VERSION=$(python3 --version 2>&1 | cut -d' ' -f2 | cut -d'.' -f1,2)
echo -e "\n${YELLOW}Python version: ${PYTHON_VERSION}${NC}"

# Create virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo -e "\n${YELLOW}Creating virtual environment...${NC}"
    python3 -m venv venv
fi

# Activate virtual environment
echo -e "\n${YELLOW}Activating virtual environment...${NC}"
source venv/bin/activate

# Install dependencies
echo -e "\n${YELLOW}Installing dependencies...${NC}"
pip install --upgrade pip
pip install -r requirements.txt

# Create .env if it doesn't exist
if [ ! -f ".env" ]; then
    echo -e "\n${YELLOW}Creating .env from .env.example...${NC}"
    cp .env.example .env
fi

# Check if Qdrant is running
echo -e "\n${YELLOW}Checking Qdrant...${NC}"
if curl -s http://localhost:6333/health > /dev/null 2>&1; then
    echo -e "${GREEN}Qdrant is running${NC}"
else
    echo -e "${RED}Qdrant is not running. Starting with Docker...${NC}"
    docker run -d --name qdrant-local -p 6333:6333 -p 6334:6334 qdrant/qdrant:latest || true
    sleep 3
fi

# Menu
echo -e "\n${GREEN}========================================${NC}"
echo -e "${GREEN}  Select an option:                     ${NC}"
echo -e "${GREEN}========================================${NC}"
echo "1. Ingest documents"
echo "2. Start API server"
echo "3. Start Streamlit frontend"
echo "4. Start both API and frontend"
echo "5. Run tests"
echo "6. Exit"

read -p "Enter your choice [1-6]: " choice

case $choice in
    1)
        echo -e "\n${YELLOW}Starting document ingestion...${NC}"
        read -p "Enter PDF source directory: " source_dir
        python scripts/ingest_documents.py --source "$source_dir"
        ;;
    2)
        echo -e "\n${YELLOW}Starting API server...${NC}"
        uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
        ;;
    3)
        echo -e "\n${YELLOW}Starting Streamlit frontend...${NC}"
        streamlit run frontend/app.py --server.port 8501
        ;;
    4)
        echo -e "\n${YELLOW}Starting API and frontend...${NC}"
        # Start API in background
        uvicorn src.api.main:app --host 0.0.0.0 --port 8000 &
        API_PID=$!
        sleep 3
        # Start Streamlit
        streamlit run frontend/app.py --server.port 8501
        # Cleanup
        kill $API_PID 2>/dev/null
        ;;
    5)
        echo -e "\n${YELLOW}Running tests...${NC}"
        pytest tests/ -v
        ;;
    6)
        echo -e "\n${GREEN}Goodbye!${NC}"
        exit 0
        ;;
    *)
        echo -e "\n${RED}Invalid choice${NC}"
        exit 1
        ;;
esac
