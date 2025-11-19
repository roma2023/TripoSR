#!/bin/bash

# TripoSR FastAPI Deployment Script for AWS EC2
# For g5.xlarge instance with Deep Learning OSS Nvidia Driver AMI

set -e

echo " Starting TripoSR FastAPI Service Deployment..."

# Update system
echo " Updating system packages..."
sudo apt-get update
sudo apt-get upgrade -y

# Install required system packages
echo " Installing system dependencies..."
sudo apt-get install -y \
    python3.10 \
    python3-pip \
    python3-venv \
    git \
    wget \
    curl \
    htop \
    tmux \
    libgl1-mesa-glx \
    libglib2.0-0

# Verify NVIDIA drivers
echo " Verifying NVIDIA GPU..."
nvidia-smi

# Create application directory
APP_DIR="/home/ubuntu/triposr-api"
echo " Setting up application directory: $APP_DIR"
mkdir -p $APP_DIR
cd $APP_DIR

# Clone TripoSR repository if not exists
if [ ! -d "TripoSR" ]; then
    echo "Cloning TripoSR repository..."
    git clone https://github.com/roma2023/TripoSR.git
fi

cd TripoSR

# Create Python virtual environment
echo "Creating Python virtual environment..."
python3 -m venv venv
source venv/bin/activate

# Upgrade pip and setuptools
echo "Upgrading pip and setuptools..."
pip install --upgrade pip setuptools>=49.6.0

# Install PyTorch with CUDA 11.8
echo "Installing PyTorch with CUDA support..."
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118

# Install requirements
echo "Installing Python dependencies..."
pip install -r requirements.txt

# Install torchmcubes with CUDA
echo "Installing torchmcubes with CUDA support..."
pip uninstall -y torchmcubes || true
pip install --no-build-isolation git+https://github.com/tatsy/torchmcubes.git@3aef8afa5f21b113afc4f4ea148baee850cbd472

# Copy environment configuration
if [ ! -f ".env" ]; then
    echo " Creating .env file..."
    cp .env.example .env
    echo " Please edit .env file with your AWS credentials and configuration"
fi

# Create systemd service
echo " Creating systemd service..."
sudo tee /etc/systemd/system/triposr-api.service > /dev/null <<EOF
[Unit]
Description=TripoSR FastAPI Service
After=network.target

[Service]
Type=simple
User=ubuntu
WorkingDirectory=$APP_DIR/TripoSR 
Environment="PATH=$APP_DIR/TripoSR/venv/bin"
EnvironmentFile=$APP_DIR/TripoSR/.env
ExecStart=$APP_DIR/TripoSR/venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF

# Reload systemd
sudo systemctl daemon-reload

# Enable and start service
echo " Enabling and starting service..."
sudo systemctl enable triposr-api
sudo systemctl start triposr-api

# Check service status
echo " Deployment complete! Checking service status..."
sudo systemctl status triposr-api --no-pager

echo ""
echo " TripoSR FastAPI Service deployed successfully!"
echo ""
echo " Useful commands:"
echo "  - View logs: sudo journalctl -u triposr-api -f"
echo "  - Stop service: sudo systemctl stop triposr-api"
echo "  - Start service: sudo systemctl start triposr-api"
echo "  - Restart service: sudo systemctl restart triposr-api"
echo "  - Check GPU: nvidia-smi"
echo ""
echo " API will be available at: http://<your-ec2-ip>:8000"
echo " API docs: http://<your-ec2-ip>:8000/docs"
echo ""
echo "  Don't forget to:"
echo "  1. Configure .env file with AWS credentials"
echo "  2. Open port 8000 in EC2 security group"
echo "  3. Restart service after configuration changes"