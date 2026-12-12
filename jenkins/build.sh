#!/bin/bash
# Jenkins Freestyle job "pdc-a2-retrain-deploy" - Execute shell build step.
# Credentials (Jenkins Credentials, injected by "Use secret text(s) or file(s)"):
#   KAGGLE_TOKEN_FILE              secret file  kaggle-api-token   (Kaggle API token)
#   DOCKERHUB_USER/DOCKERHUB_TOKEN user+pass    dockerhub-token    (Docker Hub access token)
set -euo pipefail

STUDENT_ID="FA23-BCS-123"
KAGGLE_USER="adilashfaq001"
BATCH_DATASET="$KAGGLE_USER/fa23-bcs-123-batches"
CKPT_DATASET="$KAGGLE_USER/fa23-bcs-123-ckpt"
KERNEL="$KAGGLE_USER/fa23-bcs-123-food101-train"
IMAGE="$DOCKERHUB_USER/fa23-bcs-123-food101"
APP_URL="http://localhost:8000"
APP_PORT=8000
CONTAINER="food101-app"
MAX_WAIT_HOURS=12          # Kaggle may queue GPU runs: wait while queued/running, fail only on a Kaggle error

export KAGGLE_API_TOKEN="$KAGGLE_TOKEN_FILE"          # Kaggle CLI reads the token from this file
export KAGGLE_CONFIG_DIR="$WORKSPACE/.kaggle-cfg"; mkdir -p "$KAGGLE_CONFIG_DIR"
export DOCKER_CONFIG="$WORKSPACE/.docker-cfg";     mkdir -p "$DOCKER_CONFIG"
WORK="$WORKSPACE/.pipeline"; rm -rf "$WORK"; mkdir -p "$WORK"

wait_dataset_ready () {   # $1 = dataset
  for i in $(seq 1 60); do
    st=$(kaggle datasets status "$1" 2>&1 || true)
    echo "  dataset $1 status: $st"
    case "$st" in *ready*) return 0 ;; *error*|*failed*) return 1 ;; esac
    sleep 10
  done
  echo "dataset $1 not ready after 10 min"; return 1
}

echo "=== [1] Detect new data batch ==="
if git rev-parse -q --verify HEAD~1 >/dev/null; then
  CHANGED=$(git diff --name-only --diff-filter=AM HEAD~1 HEAD -- data/ | grep -E '\.csv$' || true)
else
  CHANGED=$(git show --name-only --diff-filter=AM --pretty=format: HEAD -- data/ | grep -E '\.csv$' || true)
fi
echo "batch files changed in $(git rev-parse --short HEAD): ${CHANGED:-<none>}"
if [ -z "$CHANGED" ]; then
  echo "No new batch file under data/ - nothing to retrain. Stopping here."
  exit 0
fi
BATCH_FILE=$(echo "$CHANGED" | tail -n 1)
BATCH_NAME=$(basename "$BATCH_FILE" .csv)
head -1 "$BATCH_FILE" | tr -d '\r' | grep -qx 'image_id,label' || { echo "ERROR: $BATCH_FILE must have header image_id,label"; exit 1; }
echo "batch: $BATCH_NAME ($(($(wc -l < "$BATCH_FILE") - 1)) rows)"

echo "=== [1b] Upload batch as a new version of $BATCH_DATASET ==="
mkdir -p "$WORK/batches"
cp train.txt test.txt "$WORK/batches/"
cp "$BATCH_FILE" "$WORK/batches/batch.csv"
echo "$BATCH_NAME" > "$WORK/batches/batch_name.txt"
echo "$BUILD_NUMBER" > "$WORK/batches/build_id.txt"
echo "FA23-BCS-123 split (split.py) + latest data batch" > "$WORK/batches/split_marker.txt"
printf '{"title":"fa23-bcs-123-batches","id":"%s","licenses":[{"name":"CC0-1.0"}]}\n' "$BATCH_DATASET" > "$WORK/batches/dataset-metadata.json"
kaggle datasets version -q -p "$WORK/batches" -m "$BATCH_NAME (Jenkins build $BUILD_NUMBER)"
wait_dataset_ready "$BATCH_DATASET"
sleep 30   # let the new version propagate before the kernel mounts it

echo "=== [2] Start retraining on Kaggle (GPU T4 x2) ==="
kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4

echo "=== [3] Wait for the Kaggle run (queued/running: keep waiting, up to ${MAX_WAIT_HOURS} h; fail only on a Kaggle error) ==="
START=$(date +%s); SEEN_ACTIVE=0; LAST=""; LAST_PRINT=0; sleep 60
while true; do
  st=$(kaggle kernels status "$KERNEL" 2>&1 || true)
  el=$(( ($(date +%s) - START) / 60 ))
  state=$(echo "$st" | grep -oE 'KernelWorkerStatus\.[A-Z_]+' || echo "UNKNOWN (status check failed, retrying)")
  if [ "$state" != "$LAST" ] || [ $((el - LAST_PRINT)) -ge 15 ]; then
    echo "  [${el} min] $state"; LAST="$state"; LAST_PRINT=$el
  fi
  case "$state" in
    KernelWorkerStatus.QUEUED|KernelWorkerStatus.RUNNING) SEEN_ACTIVE=1 ;;
    KernelWorkerStatus.COMPLETE) if [ "$SEEN_ACTIVE" = 1 ] || [ "$el" -ge 5 ]; then break; fi ;;
    KernelWorkerStatus.ERROR|KernelWorkerStatus.CANCEL*)
      echo "ERROR: Kaggle reported $state for the run"
      kaggle kernels output "$KERNEL" -p "$WORK/out" -q >/dev/null 2>&1 || true
      tail -40 "$WORK/out/train_log.txt" 2>/dev/null || true
      exit 1 ;;
  esac
  if [ "$el" -ge $((MAX_WAIT_HOURS * 60)) ]; then echo "ERROR: Kaggle run not finished after ${MAX_WAIT_HOURS} h"; exit 1; fi
  sleep 60
done
echo "  Kaggle run finished after ${el} min (including time in the Kaggle queue)"

echo "=== [4] Download model.pt and metrics.json ==="
kaggle kernels output "$KERNEL" -p "$WORK/out" -q
test -s "$WORK/out/model.pt" && test -s "$WORK/out/metrics.json"
grep -h "GPU count" "$WORK/out/train_log.txt" | head -2 || true
python3 - "$WORK/out/metrics.json" "$BUILD_NUMBER" "$BATCH_NAME" <<'PY'
import json, sys
p, build, batch = sys.argv[1:]
m = json.load(open(p))
assert str(m.get("jenkins_build")) == build, f"stale Kaggle output (build {m.get('jenkins_build')} != {build})"
assert m.get("trained_on_batch") == batch, f"kernel trained on {m.get('trained_on_batch')}, expected {batch}"
m["model_version"] = f"build-{build}"
json.dump(m, open(p, "w"), indent=2)
print("new model:", {k: m[k] for k in ("accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "run_minutes")})
PY

echo "=== [5] Gate: new model vs. running app ==="
NEW_ACC=$(python3 -c "import json;print(json.load(open('$WORK/out/metrics.json'))['accuracy'])")
CUR_ACC=$(curl -fsS --max-time 15 "$APP_URL/accuracy" | python3 -c "import sys,json;print(json.load(sys.stdin)['accuracy'])" 2>/dev/null || echo 0)
echo "new accuracy = $NEW_ACC | running app accuracy = $CUR_ACC"
if ! python3 -c "import sys; sys.exit(0 if float('$NEW_ACC') > float('$CUR_ACC') else 1)"; then
  echo "New model is not better than the deployed one ($NEW_ACC <= $CUR_ACC)."
  echo "model rejected"
  exit 0
fi

echo "=== [6] Save model.pt as a new version of $CKPT_DATASET ==="
mkdir -p "$WORK/ckpt"
cp "$WORK/out/model.pt" "$WORK/out/metrics.json" "$WORK/ckpt/"
echo "FA23-BCS-123 checkpoint: model.pt + metrics.json of the deployed model" > "$WORK/ckpt/ckpt_marker.txt"
printf '{"title":"fa23-bcs-123-ckpt","id":"%s","licenses":[{"name":"CC0-1.0"}]}\n' "$CKPT_DATASET" > "$WORK/ckpt/dataset-metadata.json"
kaggle datasets version -q -p "$WORK/ckpt" -m "deployed build-$BUILD_NUMBER ($BATCH_NAME, acc $NEW_ACC)"

echo "=== [7] Deploy: build + push image, replace container ==="
mkdir -p artifacts
cp "$WORK/out/model.pt" "$WORK/out/metrics.json" artifacts/
docker build -q -t "$IMAGE:latest" -t "$IMAGE:build-$BUILD_NUMBER" .
echo "$DOCKERHUB_TOKEN" | docker login -u "$DOCKERHUB_USER" --password-stdin
docker push -q "$IMAGE:build-$BUILD_NUMBER"
docker push -q "$IMAGE:latest"
docker logout
docker rm -f "$CONTAINER" || true
docker run -d --name "$CONTAINER" --restart always -p "$APP_PORT:8000" "$IMAGE:build-$BUILD_NUMBER"
for i in $(seq 1 30); do
  if curl -fsS --max-time 5 "$APP_URL/accuracy" 2>/dev/null | grep -q "\"build-$BUILD_NUMBER\""; then break; fi
  sleep 5
done
curl -fsS "$APP_URL/accuracy"; echo
docker image prune -f >/dev/null || true

echo "model deployed"
