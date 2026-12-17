#!/bin/bash
set -euo pipefail

# StatScout Oracle Cloud Free Tier Deployment Script
# Run on a fresh Oracle Cloud ARM instance (VM.Standard.A1.Flex, 4 OCPU, 24 GB)

echo "=== StatScout Oracle Cloud Deployment ==="
echo "Instance: $(hostname)"
echo "Date: $(date)"

# 1. Install Docker
echo "--- Installing Docker ---"
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker $USER
echo "Docker installed. You may need to log out and back in for group changes."

# 2. Install Docker Compose (optional, for multi-container)
echo "--- Installing Docker Compose ---"
sudo curl -L "https://github.com/docker/compose/releases/latest/download/docker-compose-$(uname -s)-$(uname -m)" -o /usr/local/bin/docker-compose
sudo chmod +x /usr/local/bin/docker-compose

# 3. Clone repository
echo "--- Cloning StatScout ---"
cd /home/ubuntu
if [ ! -d "StatScout" ]; then
    git clone https://github.com/malikoliver25/StatScout.git
fi
cd StatScout

# 4. Build Docker image
echo "--- Building Docker image ---"
docker build -f deploy/Dockerfile -t statscout:latest .

# 5. Create environment file
echo "--- Setting up environment ---"
sudo mkdir -p /etc/statscout
if [ ! -f /etc/statscout/env ]; then
    sudo cp deploy/systemd/statscout.env.template /etc/statscout/env
    echo "Created /etc/statscout/env - EDIT THIS FILE with your credentials!"
    echo "sudo nano /etc/statscout/env"
fi

# 6. Create data directory
echo "--- Creating data directory ---"
mkdir -p /home/ubuntu/StatScout/data

# 7. Install systemd service
echo "--- Installing systemd service ---"
sudo cp deploy/systemd/statscout.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable statscout

# 8. Create helper scripts
echo "--- Creating helper scripts ---"
cat > /home/ubuntu/start-statscout.sh << 'EOF'
#!/bin/bash
sudo systemctl start statscout
sudo systemctl status statscout
EOF
chmod +x /home/ubuntu/start-statscout.sh

cat > /home/ubuntu/stop-statscout.sh << 'EOF'
#!/bin/bash
sudo systemctl stop statscout
EOF
chmod +x /home/ubuntu/stop-statscout.sh

cat > /home/ubuntu/logs-statscout.sh << 'EOF'
#!/bin/bash
sudo journalctl -u statscout -f
EOF
chmod +x /home/ubuntu/logs-statscout.sh

cat > /home/ubuntu/update-statscout.sh << 'EOF'
#!/bin/bash
cd /home/ubuntu/StatScout
git pull
docker build -f deploy/Dockerfile -t statscout:latest .
sudo systemctl restart statscout
EOF
chmod +x /home/ubuntu/update-statscout.sh

# 9. Configure firewall (Oracle Cloud uses iptables)
echo "--- Configuring firewall ---"
sudo iptables -I INPUT 6 -p tcp --dport 80 -j ACCEPT
sudo iptables -I INPUT 6 -p tcp --dport 443 -j ACCEPT
sudo iptables -I INPUT 6 -p tcp --dport 8080 -j ACCEPT
sudo netfilter-persistent save 2>/dev/null || true

# 10. Setup log rotation
echo "--- Setting up log rotation ---"
sudo tee /etc/logrotate.d/statscout > /dev/null << 'EOF'
/var/log/statscout/*.log {
    daily
    rotate 14
    compress
    delaycompress
    missingok
    notifempty
    create 644 ubuntu ubuntu
}
EOF

echo ""
echo "=== Deployment Complete ==="
echo ""
echo "NEXT STEPS (required):"
echo "1. Edit credentials: sudo nano /etc/statscout/env"
echo "2. Add your API keys (Pinnacle, DraftKings, FanDuel, BetMGM, Caesars, Twitter, Odds API, etc.)"
echo "3. Start service: ./start-statscout.sh"
echo "4. View logs: ./logs-statscout.sh"
echo "5. Update later: ./update-statscout.sh"
echo ""
echo "The orchestrator runs 24/7 with self-scheduling (3 runs/day at 06:00, 14:00, 22:00 UTC)."
echo "LiveBettingAgent maintains persistent WebSocket connections to 5 sportsbooks."
echo ""
echo "Monitor with: sudo systemctl status statscout"