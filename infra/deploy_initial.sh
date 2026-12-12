#!/bin/bash
# One-time deployment of the first (Part-I) model, run on the EC2 VM.
# Expects /tmp/initial/model.pt and /tmp/initial/metrics.json (from the first Kaggle run)
# and the Docker Hub token on stdin. Later deployments are done by the Jenkins job.
set -euo pipefail
IMAGE="adilashfaq/fa23-bcs-123-food101"
TAG="build-0"
read -r DOCKERHUB_TOKEN

rm -rf /tmp/initial/repo
git clone -q https://github.com/AdilAshfaq001/pdc-a2-fa23-bcs-123.git /tmp/initial/repo
cd /tmp/initial/repo
mkdir -p artifacts
cp /tmp/initial/model.pt /tmp/initial/metrics.json artifacts/

docker build -t "$IMAGE:latest" -t "$IMAGE:$TAG" .
export DOCKER_CONFIG=$(mktemp -d)
echo "$DOCKERHUB_TOKEN" | docker login -u adilashfaq --password-stdin
docker push "$IMAGE:$TAG"
docker push "$IMAGE:latest"
docker logout; rm -rf "$DOCKER_CONFIG"

docker rm -f food101-app 2>/dev/null || true
docker run -d --name food101-app --restart always -p 8000:8000 "$IMAGE:$TAG"
for i in $(seq 1 40); do curl -fs localhost:8000/health >/dev/null 2>&1 && break; sleep 2; done
curl -s localhost:8000/accuracy; echo
