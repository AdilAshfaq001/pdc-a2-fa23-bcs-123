#!/bin/bash
# One-time setup of the PDC-A2 EC2 VM (Ubuntu 24.04): Docker, Jenkins LTS, Kaggle CLI.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

# 4 GB swap as headroom for docker builds next to Jenkins + the app
if [ ! -f /swapfile ]; then
  fallocate -l 4G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile
  echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi

rm -f /etc/apt/sources.list.d/jenkins.list   # (re)added below with the current signing key
apt-get update -y
apt-get install -y ca-certificates curl gnupg git jq python3-venv python3-pip fontconfig openjdk-21-jre-headless

# Docker Engine (official repo)
install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo $VERSION_CODENAME) stable" > /etc/apt/sources.list.d/docker.list

# Jenkins LTS (official repo)
wget -q -O /etc/apt/keyrings/jenkins-keyring.asc https://pkg.jenkins.io/debian-stable/jenkins.io-2026.key
gpg --show-keys /etc/apt/keyrings/jenkins-keyring.asc | grep -q 5E386EADB55F01504CAE8BCF7198F4B714ABFC68
echo "deb [signed-by=/etc/apt/keyrings/jenkins-keyring.asc] https://pkg.jenkins.io/debian-stable binary/" > /etc/apt/sources.list.d/jenkins.list

apt-get update -y
apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin jenkins
systemctl enable --now docker

# Jenkins: run as service on 8080, may use docker, setup wizard disabled (configured by script)
usermod -aG docker jenkins
mkdir -p /etc/systemd/system/jenkins.service.d
cat > /etc/systemd/system/jenkins.service.d/override.conf <<'EOF'
[Service]
Environment="JAVA_OPTS=-Djava.awt.headless=true -Djenkins.install.runSetupWizard=false -Xmx1g"
EOF

# Kaggle CLI for the build step
python3 -m venv /opt/kaggle-venv
/opt/kaggle-venv/bin/pip install -q --upgrade pip
/opt/kaggle-venv/bin/pip install -q six kaggle==2.2.5
ln -sf /opt/kaggle-venv/bin/kaggle /usr/local/bin/kaggle

systemctl daemon-reload
systemctl enable jenkins
echo "provision done"
