"""Food-101 classifier - multi-GPU training on Kaggle (GPU T4 x2) with PyTorch DDP.

Two cases (decided by the checkpoint dataset):
  * First run  - no model.pt yet: ImageNet-pretrained ResNet-50, all of train.txt, FIRST_EPOCHS epochs.
  * Later runs - model.pt exists: load it, train RETRAIN_EPOCHS more epochs on the new batch rows
                 plus RETRAIN_EXTRA random images from train.txt.
Accuracy is always top-1 on test.txt (never trained on).

Inputs (Kaggle dataset_sources):
  dansbecker/food-101                  images/<class>/<id>.jpg, meta/classes.txt
  <user>/fa23-bcs-123-batches          train.txt, test.txt, [batch.csv, batch_name.txt, build_id.txt]
  <user>/fa23-bcs-123-ckpt             [model.pt, metrics.json]
Outputs (/kaggle/working): model.pt, metrics.json, train_log.txt
"""
BENCH = False            # True only for the 1-GPU vs 2-GPU epoch-time benchmark kernel

STUDENT_ID = "FA23-BCS-123"
FIRST_EPOCHS = 16
RETRAIN_EPOCHS = 5
RETRAIN_EXTRA = 30000
IMG = 224                # cached / train / test resolution
BATCH_PER_GPU = 128
LR_FIRST = 0.05         # peak LR for global batch 256 (SGD + nesterov)
LR_RETRAIN = 0.003
WD = 5e-5
DECODE_WORKERS = 16      # image reads from /kaggle/input are I/O-latency bound

import os, sys, json, time, random, math, mmap, csv, socket, subprocess, threading, queue
import multiprocessing as mp
import numpy as np
from PIL import Image

T0 = time.time()
OUT = "/kaggle/working"
LOG_FILE = os.path.join(OUT, "train_log.txt")


def log(*a):
    msg = f"[{(time.time() - T0) / 60:6.2f} min] " + " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(LOG_FILE, "a") as f:
        f.write(msg + "\n")


# --------------------------------------------------------------------------- data
def load_square(path, size=IMG):
    """Decode JPEG, resize shorter side to `size`, centre-crop size x size (same code as the web app)."""
    im = Image.open(path)
    im.draft("RGB", (size, size))
    im = im.convert("RGB")
    w, h = im.size
    s = size / min(w, h)
    nw, nh = max(size, round(w * s)), max(size, round(h * s))
    im = im.resize((nw, nh), Image.BILINEAR)
    l, t = (nw - size) // 2, (nh - size) // 2
    return np.asarray(im.crop((l, t, l + size, t + size)), dtype=np.uint8)


def find_inputs(root="/kaggle/input"):
    food = batches = ckpt = None
    for dirpath, dirnames, filenames in os.walk(root):
        if food is None and os.path.isdir(os.path.join(dirpath, "images", "apple_pie")):
            food = dirpath
        if "split_marker.txt" in filenames:
            batches = dirpath
        if "ckpt_marker.txt" in filenames:
            ckpt = dirpath
        dirnames[:] = [d for d in dirnames if d not in ("images", "__MACOSX")]
    return food, batches, ckpt


_BUF = None
_PATHS = None


def _fill(start):
    arr = np.frombuffer(_BUF, dtype=np.uint8).reshape(len(_PATHS), IMG, IMG, 3)
    bad = 0
    for i in range(start, min(start + 256, len(_PATHS))):
        try:
            arr[i] = load_square(_PATHS[i])
        except Exception:
            arr[i] = 0
            bad += 1
    return bad


def build_cache(paths):
    """Decode every image once into an anonymous shared mmap (visible to forked DDP workers)."""
    global _BUF, _PATHS
    n = len(paths)
    _BUF = mmap.mmap(-1, n * IMG * IMG * 3)
    _PATHS = paths
    t = time.time()
    bad = 0
    with mp.get_context("fork").Pool(DECODE_WORKERS) as pool:
        for k, b in enumerate(pool.imap_unordered(_fill, range(0, n, 256))):
            bad += b
            if k % 60 == 0:
                log(f"  decoded {min((k + 1) * 256, n)}/{n} images")
    log(f"image cache ready: {n} images, {n * IMG * IMG * 3 / 1e9:.1f} GB, "
        f"{time.time() - t:.0f}s, unreadable={bad}")
    return np.frombuffer(_BUF, dtype=np.uint8).reshape(n, IMG, IMG, 3)


# --------------------------------------------------------------------------- DDP worker
G = {}   # shared with forked workers (no pickling needed with the fork start method)


def worker(rank, world, job):
    import torch, torch.nn as nn, torch.nn.functional as F, torch.distributed as dist, torchvision
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=f"tcp://127.0.0.1:{job['port']}", rank=rank, world_size=world)
    dev = torch.device("cuda", rank)
    torch.backends.cudnn.benchmark = True
    if rank == 0:
        names = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        log(f"GPU count visible to PyTorch: {torch.cuda.device_count()} {names} | DDP world size: {world}")

    cache, labels = G["cache"], G["labels"]
    train_idx, test_idx = G["train_idx"], G["test_idx"]

    model = torchvision.models.resnet50()
    model.fc = nn.Linear(model.fc.in_features, 101)
    if job["init"] == "imagenet":
        sd = torch.load(G["imagenet_path"], map_location="cpu")
        sd = {k: v for k, v in sd.items() if not k.startswith("fc.")}
        model.load_state_dict(sd, strict=False)
    else:
        model.load_state_dict(torch.load(job["init"], map_location="cpu")["state_dict"])
    model = model.to(dev, memory_format=torch.channels_last)
    model = nn.parallel.DistributedDataParallel(model, device_ids=[rank])

    decay, no_decay = [], []
    for n_, p in model.named_parameters():
        (no_decay if p.ndim <= 1 else decay).append(p)
    opt = torch.optim.SGD([{"params": decay, "weight_decay": WD}, {"params": no_decay, "weight_decay": 0}],
                          lr=job["lr"], momentum=0.9, nesterov=True)
    try:
        scaler = torch.amp.GradScaler("cuda")
        autocast = lambda: torch.amp.autocast("cuda", dtype=torch.float16)
    except AttributeError:
        scaler = torch.cuda.amp.GradScaler()
        autocast = lambda: torch.cuda.amp.autocast(dtype=torch.float16)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    B = BATCH_PER_GPU
    steps = len(train_idx) // (B * world)
    total = steps * job["epochs"]
    warm = job["warmup_steps"]

    def lr_at(it):
        if it < warm:
            return job["lr"] * (it + 1) / warm
        return job["lr"] * 0.5 * (1 + math.cos(math.pi * (it - warm) / max(1, total - warm)))

    def gpu_aug(x):
        x = x.permute(0, 3, 1, 2).float().div_(255)
        n = x.shape[0]
        area = torch.empty(n, device=dev).uniform_(0.25, 1.0)
        r = torch.exp(torch.empty(n, device=dev).uniform_(math.log(3 / 4), math.log(4 / 3)))
        sw, sh = torch.sqrt(area * r).clamp(max=1), torch.sqrt(area / r).clamp(max=1)
        cx, cy = (torch.rand(n, device=dev) * 2 - 1) * (1 - sw), (torch.rand(n, device=dev) * 2 - 1) * (1 - sh)
        flip = torch.where(torch.rand(n, device=dev) < 0.5, -1.0, 1.0)
        theta = torch.zeros(n, 2, 3, device=dev)
        theta[:, 0, 0], theta[:, 0, 2], theta[:, 1, 1], theta[:, 1, 2] = sw * flip, cx, sh, cy
        grid = F.affine_grid(theta, (n, 3, IMG, IMG), align_corners=False)
        x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
        b = torch.empty(n, 1, 1, 1, device=dev).uniform_(0.8, 1.2)       # brightness
        c = torch.empty(n, 1, 1, 1, device=dev).uniform_(0.8, 1.2)       # contrast
        m = x.mean(dim=(1, 2, 3), keepdim=True)
        x = ((x - m) * c + m) * b
        x = x.clamp_(0, 1)
        return ((x - mean) / std).contiguous(memory_format=torch.channels_last)

    def loader(order):
        q = queue.Queue(maxsize=6)

        def run():
            for s in range(steps):
                ii = np.sort(order[s * B:(s + 1) * B])
                q.put((torch.from_numpy(cache[ii]).pin_memory(), torch.from_numpy(labels[ii]).pin_memory()))
            q.put(None)
        threading.Thread(target=run, daemon=True).start()
        while True:
            item = q.get()
            if item is None:
                return
            yield item

    epoch_secs, it = [], 0
    for ep in range(job["epochs"]):
        model.train()
        perm = np.random.RandomState(job["seed"] + ep).permutation(train_idx)
        order = perm[rank::world][:steps * B]
        torch.cuda.synchronize(); dist.barrier()
        t_ep = time.time(); seen = 0; loss_sum = torch.zeros((), device=dev)
        for s, (x, y) in enumerate(loader(order)):
            for g in opt.param_groups:
                g["lr"] = lr_at(it)
            x = gpu_aug(x.to(dev, non_blocking=True))
            y = y.to(dev, non_blocking=True)
            with autocast():
                loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            loss_sum += loss.detach(); seen += x.shape[0]; it += 1
            if rank == 0 and (s + 1) % 100 == 0:
                log(f"  ep {ep + 1} step {s + 1}/{steps} loss {loss.item():.3f} "
                    f"lr {lr_at(it):.4f} {seen * world / (time.time() - t_ep):.0f} img/s")
        torch.cuda.synchronize(); dist.barrier()
        dt = time.time() - t_ep
        epoch_secs.append(dt)
        if rank == 0:
            log(f"epoch {ep + 1}/{job['epochs']} done in {dt:.1f}s ({len(order) * world / dt:.0f} img/s, "
                f"{world} GPU), mean loss {(loss_sum / max(1, steps)).item():.3f}")

    acc = None
    if job["evaluate"]:
        model.eval()
        mine = test_idx[rank::world]
        correct = torch.zeros((), device=dev, dtype=torch.long)
        count = torch.zeros((), device=dev, dtype=torch.long)
        with torch.no_grad(), autocast():
            for s in range(0, len(mine), 256):
                ii = mine[s:s + 256]
                x = torch.from_numpy(cache[ii]).to(dev).permute(0, 3, 1, 2).float().div_(255)
                x = ((x - mean) / std).contiguous(memory_format=torch.channels_last)
                pred = model(x).argmax(1)
                correct += (pred == torch.from_numpy(labels[ii]).to(dev)).sum()
                count += len(ii)
        dist.all_reduce(correct); dist.all_reduce(count)
        acc = correct.item() / count.item()
        if rank == 0:
            log(f"TEST top-1 accuracy: {acc:.4f} ({correct.item()}/{count.item()})")

    if rank == 0:
        if job["save"]:
            torch.save({"state_dict": model.module.state_dict(), "classes": G["classes"], "img_size": IMG},
                       os.path.join(OUT, "model.pt"))
            log("saved model.pt")
        with open(job["result"], "w") as f:
            json.dump({"accuracy": acc, "epoch_seconds": epoch_secs, "world": world}, f)
    dist.barrier()
    dist.destroy_process_group()


def run_ddp(world, job):
    import torch.multiprocessing as tmp
    s = socket.socket(); s.bind(("127.0.0.1", 0)); job["port"] = s.getsockname()[1]; s.close()
    tmp.start_processes(worker, args=(world, job), nprocs=world, start_method="fork")
    with open(job["result"]) as f:
        return json.load(f)


# --------------------------------------------------------------------------- main
def main():
    open(LOG_FILE, "w").close()
    smi = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.strip().splitlines()
    ngpu = len(smi)
    log(f"GPU count (nvidia-smi): {ngpu}")
    for line in smi:
        log("  " + line)
    if ngpu < 1:
        raise SystemExit("no GPU attached")

    food, bdir, cdir = find_inputs()
    log(f"food-101: {food}\nbatches: {bdir}\ncheckpoint: {cdir}")
    classes = sorted(l.strip() for l in open(os.path.join(food, "meta", "classes.txt")) if l.strip())
    cidx = {c: i for i, c in enumerate(classes)}
    rd = lambda p: [l.strip() for l in open(p) if l.strip()]
    train_ids, test_ids = rd(os.path.join(bdir, "train.txt")), rd(os.path.join(bdir, "test.txt"))
    opt_txt = lambda name, d: open(os.path.join(bdir, name)).read().strip() if os.path.exists(os.path.join(bdir, name)) else d
    build_id = opt_txt("build_id.txt", "manual")
    batch_name = opt_txt("batch_name.txt", "none")
    ckpt = os.path.join(cdir, "model.pt") if cdir and os.path.exists(os.path.join(cdir, "model.pt")) else None
    log(f"train.txt={len(train_ids)} test.txt={len(test_ids)} batch={batch_name} build_id={build_id} ckpt={ckpt}")

    if BENCH:
        mode = "bench"
        items = [(i, cidx[i.split('/')[0]]) for i in train_ids]
    elif ckpt is None:
        mode = "first"
        items = [(i, cidx[i.split('/')[0]]) for i in train_ids]
    else:
        mode = "retrain"
        rows = []
        with open(os.path.join(bdir, "batch.csv"), newline="") as f:
            for r in csv.DictReader(f):
                iid, lab = r["image_id"].strip(), r["label"].strip()
                if iid and lab in cidx:
                    rows.append((iid, cidx[lab]))       # class always taken from the label column
        rng = random.Random(f"{build_id}-{batch_name}")
        extra = rng.sample(train_ids, min(RETRAIN_EXTRA, len(train_ids)))
        log(f"retrain set: {len(rows)} batch rows + {len(extra)} random train.txt images")
        items = rows + [(i, cidx[i.split('/')[0]]) for i in extra]
    log(f"MODE = {mode}")

    tests = [] if mode == "bench" else [(i, cidx[i.split('/')[0]]) for i in test_ids]
    allitems = items + tests
    paths = [os.path.join(food, "images", i + ".jpg") for i, _ in allitems]
    G["labels"] = np.array([c for _, c in allitems], dtype=np.int64)
    G["train_idx"] = np.arange(len(items))
    G["test_idx"] = np.arange(len(items), len(allitems))
    G["classes"] = classes
    G["cache"] = build_cache(paths)

    if mode in ("first", "bench"):
        import torch, torchvision     # CPU only in the parent: CUDA is never initialised before fork
        w = torchvision.models.ResNet50_Weights.IMAGENET1K_V2
        G["imagenet_path"] = "/tmp/resnet50_imagenet.pt"
        torch.save(w.get_state_dict(progress=False), G["imagenet_path"])
        log("ImageNet-pretrained ResNet-50 weights loaded (IMAGENET1K_V2)")

    result = "/tmp/result.json"
    if mode == "bench":
        bench = {}
        for world in (1, ngpu):
            r = run_ddp(world, dict(init="imagenet", epochs=1, lr=LR_FIRST * world / 2, warmup_steps=50,
                                    seed=1, evaluate=False, save=False, result=result))
            bench[f"{world}_gpu_epoch_seconds"] = r["epoch_seconds"][0]
            log(f"BENCH: one epoch over {len(items)} images on {world} GPU(s): {r['epoch_seconds'][0]:.1f}s")
        bench["speedup"] = bench[f"1_gpu_epoch_seconds"] / bench[f"{ngpu}_gpu_epoch_seconds"]
        bench["images_per_epoch"] = len(items)
        log(f"BENCH speedup {ngpu} GPUs vs 1 GPU: {bench['speedup']:.2f}x")
        json.dump(bench, open(os.path.join(OUT, "bench.json"), "w"), indent=2)
        return

    if mode == "first":
        steps = len(items) // (BATCH_PER_GPU * ngpu)
        job = dict(init="imagenet", epochs=FIRST_EPOCHS, lr=LR_FIRST, warmup_steps=steps,
                   seed=0, evaluate=True, save=True, result=result)
    else:
        job = dict(init=ckpt, epochs=RETRAIN_EPOCHS, lr=LR_RETRAIN, warmup_steps=20,
                   seed=sum(map(ord, build_id + batch_name)), evaluate=True, save=True, result=result)
    r = run_ddp(ngpu, job)
    minutes = round((time.time() - T0) / 60, 1)

    if mode == "first":
        metrics = {"accuracy": round(r["accuracy"], 4), "model_version": "build-0", "trained_on_batch": "none",
                   "gpus": ngpu, "train_minutes": minutes, "student_id": STUDENT_ID}
        first = {"train_minutes": minutes, "gpus": ngpu}
    else:
        prev = json.load(open(os.path.join(cdir, "metrics.json")))
        metrics = {"accuracy": round(r["accuracy"], 4), "model_version": f"build-{build_id}",
                   "trained_on_batch": batch_name, "gpus": prev["gpus"], "train_minutes": prev["train_minutes"],
                   "student_id": STUDENT_ID}
    metrics.update({"mode": mode, "run_minutes": minutes, "epochs": job["epochs"],
                    "epoch_seconds": [round(s, 1) for s in r["epoch_seconds"]], "train_images": len(items),
                    "test_images": len(tests), "jenkins_build": build_id, "run_gpus": ngpu,
                    "previous_accuracy": None if mode == "first" else prev.get("accuracy")})
    json.dump(metrics, open(os.path.join(OUT, "metrics.json"), "w"), indent=2)
    log("metrics.json: " + json.dumps(metrics))


if __name__ == "__main__":
    main()
