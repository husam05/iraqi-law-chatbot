# Iraqi Law Chatbot - Deployment Guide

## Developed by Algones

---

## VPS Requirements

| Resource | Minimum | Recommended |
|----------|---------|-------------|
| **RAM** | 8 GB | 16 GB |
| **CPU** | 4 cores | 8 cores |
| **Storage** | 50 GB SSD | 100 GB SSD |
| **OS** | Ubuntu 22.04 LTS | Ubuntu 22.04 LTS |

---

## Quick Deployment Steps

### 1. Server Setup

```bash
# Update system
sudo apt update && sudo apt upgrade -y

# Install Docker
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker $USER

# Install Docker Compose
sudo apt install docker-compose-plugin -y

# Logout and login again to apply docker group
```

### 2. Upload Project Files

From your local machine:
```bash
# Create project directory on server
ssh user@your-server "mkdir -p ~/iraqi-law-chatbot"

# Upload project (excluding large files)
rsync -avz --progress \
  --exclude 'data/raw/*' \
  --exclude 'models/*' \
  --exclude '__pycache__' \
  --exclude '.git' \
  /home/ai/Desktop/low/iraqi-law-chatbot/ \
  user@your-server:~/iraqi-law-chatbot/
```

### 3. Upload PDF Documents

```bash
# Upload Iraqi law PDFs
rsync -avz --progress \
  "/home/ai/Desktop/low/القوانين العراقية/القوانين العراقية/" \
  user@your-server:~/iraqi-law-chatbot/data/raw/
```

### 4. Deploy with Docker

```bash
# SSH into server
ssh user@your-server

# Navigate to project
cd ~/iraqi-law-chatbot

# Build and start services
docker compose up -d --build

# Check status
docker compose ps

# View logs
docker compose logs -f
```

### 5. Ingest Documents

```bash
# Run ingestion script inside container
docker compose exec api python scripts/ingest_documents.py \
  --source /app/data/raw \
  --use-memory-store
```

---

## Access Points

| Service | URL | Description |
|---------|-----|-------------|
| Frontend | http://your-server:8501 | Main chat interface |
| API | http://your-server:8000 | REST API |
| API Docs | http://your-server:8000/docs | Swagger documentation |
| Health | http://your-server:8000/health | Health check endpoint |

---

## Production Setup (with Nginx & SSL)

### 1. Point Domain to Server

Add DNS A record pointing your domain to server IP.

### 2. Enable Nginx Profile

```bash
# Edit docker-compose.yml to remove 'profiles: [production]' from nginx service
# Or use the production profile:
docker compose --profile production up -d
```

### 3. Get SSL Certificate (Let's Encrypt)

```bash
# Install certbot
sudo apt install certbot -y

# Get certificate
sudo certbot certonly --standalone -d your-domain.com

# Copy certificates
sudo cp /etc/letsencrypt/live/your-domain.com/fullchain.pem ./nginx/ssl/
sudo cp /etc/letsencrypt/live/your-domain.com/privkey.pem ./nginx/ssl/
```

### 4. Update Nginx Config

Edit `nginx/nginx.conf` and uncomment the HTTPS server block.

---

## Useful Commands

```bash
# View all logs
docker compose logs -f

# View specific service logs
docker compose logs -f api
docker compose logs -f frontend

# Restart services
docker compose restart

# Stop all services
docker compose down

# Stop and remove volumes (WARNING: deletes data)
docker compose down -v

# Check container resource usage
docker stats

# Enter container shell
docker compose exec api bash
```

---

## Troubleshooting

### Port Already in Use
```bash
# Check what's using the port
sudo lsof -i :8000
sudo lsof -i :8501

# Kill process
sudo kill -9 <PID>
```

### Out of Memory
```bash
# Check memory usage
free -h

# Add swap space
sudo fallocate -l 4G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
```

### Slow Embedding Generation
The first run downloads the embedding model (~2GB). This is normal and only happens once.

---

## Security Checklist

- [ ] Change default passwords
- [ ] Set up firewall (ufw)
- [ ] Enable SSL/HTTPS
- [ ] Disable root SSH login
- [ ] Set up fail2ban
- [ ] Regular backups of `/data/vectors`

---

## Firewall Setup

```bash
# Enable UFW
sudo ufw enable

# Allow SSH
sudo ufw allow 22/tcp

# Allow HTTP/HTTPS
sudo ufw allow 80/tcp
sudo ufw allow 443/tcp

# Check status
sudo ufw status
```

---

## Backup & Restore

### Backup
```bash
# Backup vector data
docker compose exec qdrant tar -czf /tmp/backup.tar.gz /qdrant/storage
docker cp iraqi-law-qdrant:/tmp/backup.tar.gz ./backups/
```

### Restore
```bash
# Restore vector data
docker cp ./backups/backup.tar.gz iraqi-law-qdrant:/tmp/
docker compose exec qdrant tar -xzf /tmp/backup.tar.gz -C /
docker compose restart qdrant
```

---

**Developed by Algones** | Iraqi Law AI Assistant
