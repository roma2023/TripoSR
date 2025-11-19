ssh -i your-key.pem ubuntu@<ec2-ip>

# Upload files
scp -i your-key.pem -r /path/to/triposr-api ubuntu@<ec2-ip>:~/

# Run deployment
cd ~/triposr-api
chmod +x deploy.sh
./deploy.sh

# Configure .env
nano .env
# Add your AWS credentials and API key

# Restart service
sudo systemctl restart triposr-api