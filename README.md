# PDC Assignment 2 — Food-101 multi-GPU training, containerized serving and Jenkins retraining

**Student:** Adil Ashfaq (FA23-BCS-123) · CSC334 Parallel and Distributed Computing

| Service | URL |
|---|---|
| Web app | http://54.252.150.21:8000/accuracy · `POST /predict` (multipart field `image`) |
| Jenkins | http://54.252.150.21:8080/job/pdc-a2-retrain-deploy/ (anonymous read) |
| Docker Hub | https://hub.docker.com/r/adilashfaq/fa23-bcs-123-food101 (`latest`, `build-N`) |

## Repository layout

```
config/FA23-BCS-123.json   personal split config (seed, fractions)
split.py                   instructor's split script (Appendix A, unchanged)
train.txt / test.txt       my split: 70,700 / 20,200 image ids (class/id)
data/                      data batches (data/batch_XX.csv: image_id,label) - a push here triggers retraining
kaggle/train.py            Kaggle training script (PyTorch DDP on GPU T4 x2)
kaggle/kernel-metadata.json
app/                       FastAPI service (GET /accuracy, POST /predict)
Dockerfile                 serving image (CPU PyTorch + model.pt + metrics.json)
jenkins/build.sh           the Jenkins "Execute shell" build step
infra/                     VM provisioning and Jenkins job definition
```

## Training (Kaggle, GPU T4 x2)

`kaggle/train.py` fine-tunes an ImageNet-pretrained ResNet-50 with **PyTorch DistributedDataParallel** on both T4 GPUs
(one process per GPU, NCCL all-reduce of gradients, mixed precision). Images are read from the attached
`dansbecker/food-101` dataset, decoded once into a shared in-memory cache (224×224) and augmented on the GPU
(random-resized crop, flip, brightness/contrast).

* **First run** (checkpoint dataset has no `model.pt`): all of `train.txt`, 16 epochs.
* **Retrain** (checkpoint exists): load `model.pt`, 5 epochs on the new batch rows (class from the `label` column)
  plus 30,000 random `train.txt` images.
* Accuracy = top-1 on `test.txt` (never used for training). The run writes `model.pt` and `metrics.json`.

Kaggle datasets: `adilashfaq001/fa23-bcs-123-batches` (split + current batch, private) and
`adilashfaq001/fa23-bcs-123-ckpt` (model.pt + metrics.json of the deployed model, private).

## Serving

```bash
docker run -d --restart always -p 8000:8000 adilashfaq/fa23-bcs-123-food101:latest
curl http://localhost:8000/accuracy
curl -F image=@apple_pie.jpg http://localhost:8000/predict
```

`/accuracy` is read from the `metrics.json` packaged in the image, so it always describes the served model.

## Jenkins pipeline (Freestyle job `pdc-a2-retrain-deploy`)

GitHub push → webhook `http://54.252.150.21:8080/github-webhook/` → `jenkins/build.sh`:

1. find the batch CSV added/changed in the last commit under `data/` (none → stop);
   upload it as a new version of the batches dataset and wait until it is ready;
2. `kaggle kernels push -p kaggle/ --accelerator NvidiaTeslaT4` (GPU T4 x2);
3. poll `kaggle kernels status`: keep waiting while the run is queued or running (up to 12 h),
   fail only if Kaggle reports an error;
4. `kaggle kernels output` → `model.pt`, `metrics.json`;
5. gate: new accuracy vs. `curl $APP_URL/accuracy` (0 if down) —
   better → new checkpoint version, `docker build`, push `:latest` + `:build-$BUILD_NUMBER`,
   replace the container, **"model deployed"**; otherwise **"model rejected"** (build still succeeds).

Kaggle API token and Docker Hub token are Jenkins credentials (`kaggle-api-token`, `dockerhub-token`).
