"""crackbench: training and evaluation module for the cross-dataset crack-segmentation benchmark.

Used by the notebook notebooks/crack_benchmark_colab.ipynb. The data root defaults to the Google Drive
folder used for the paper and can be changed with the environment variable CRACKBENCH_BASE.

Expected layout under BASE:
    splits/splits_v1_cache.csv     (written by the notebook, one row per image, with cache_path and split)
    data/cache384/*.npz            (images and masks resized to a short side of 384 px)
    outputs/runs/<run_id>/         (result.json, log.csv, per_image_*.csv, preds_*.npz, ckpt_*.pt)
"""
import os, json, time, random
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

BASE = os.environ.get("CRACKBENCH_BASE", "/content/drive/MyDrive/crack_benchmark")
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
CROP = 384
_CACHE = {}


def get_arrays(path):
    if path not in _CACHE:
        z = np.load(path)
        _CACHE[path] = (z["img"], z["mask"])
    return _CACHE[path]


def load_splits():
    return pd.read_csv(f"{BASE}/splits/splits_v1_cache.csv", dtype={"name": str})


def select(sp, datasets, split):
    m = sp.dataset.isin(datasets)
    if split != "all":
        m &= (sp.split == split)
    return sp[m].reset_index(drop=True)


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


class CrackDS(Dataset):
    def __init__(self, df, train, scale_range=None):
        self.names = df["name"].tolist()
        self.paths = df["cache_path"].tolist()
        self.train = train
        self.scale_range = scale_range
        for p in self.paths:
            get_arrays(p)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img, msk = get_arrays(self.paths[i])
        if self.train:
            if self.scale_range is not None:
                import cv2
                s = float(np.exp(random.uniform(np.log(self.scale_range[0]),
                                                np.log(self.scale_range[1]))))
                h0, w0 = msk.shape
                nh, nw = max(int(round(h0 * s)), 8), max(int(round(w0 * s)), 8)
                interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
                img = cv2.resize(img, (nw, nh), interpolation=interp)
                msk = (cv2.resize(msk.astype(np.float32), (nw, nh),
                                  interpolation=interp) >= 0.5).astype(np.uint8)
                ph, pw = max(CROP - nh, 0), max(CROP - nw, 0)
                if ph or pw:
                    img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
                    msk = cv2.copyMakeBorder(msk, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
            h, w = msk.shape
            y0 = random.randint(0, h - CROP) if h > CROP else 0
            x0 = random.randint(0, w - CROP) if w > CROP else 0
            img = img[y0:y0 + CROP, x0:x0 + CROP]
            msk = msk[y0:y0 + CROP, x0:x0 + CROP]
            if random.random() < 0.5:
                img, msk = img[:, ::-1], msk[:, ::-1]
            if random.random() < 0.5:
                img, msk = img[::-1], msk[::-1]
            img = img.astype(np.float32) / 255.0
            a = 1.0 + (random.random() - 0.5) * 0.4
            b = (random.random() - 0.5) * 0.2
            img = np.clip(img * a + b, 0.0, 1.0)
        else:
            img = img.astype(np.float32) / 255.0
        img = (img - MEAN) / STD
        x = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))
        y = torch.from_numpy(np.ascontiguousarray(msk[None].astype(np.float32)))
        return x, y


def pad32(x):
    _, _, h, w = x.shape
    ph, pw = (32 - h % 32) % 32, (32 - w % 32) % 32
    if ph or pw:
        x = F.pad(x, (0, pw, 0, ph), mode="reflect")
    return x, h, w


def loss_fn(logits, y):
    bce = F.binary_cross_entropy_with_logits(logits, y)
    p = torch.sigmoid(logits)
    inter = (p * y).sum((1, 2, 3))
    den = p.sum((1, 2, 3)) + y.sum((1, 2, 3))
    dice = 1.0 - ((2 * inter + 1.0) / (den + 1.0)).mean()
    return bce + dice


@torch.no_grad()
def evaluate(model, df, thr=0.5, keep_preds=False):
    model.eval()
    ds = CrackDS(df, train=False)
    tp = fp = fn = 0.0
    rows, preds = [], {}
    for i in range(len(ds)):
        x, y = ds[i]
        xp, h, w = pad32(x[None].cuda())
        with torch.autocast("cuda", dtype=torch.float16):
            lg = model(xp)
        p = torch.sigmoid(lg.float())[0, :, :h, :w]
        pb = (p > thr).float()
        yy = y.cuda()
        t = float((pb * yy).sum())
        a = float((pb * (1 - yy)).sum())
        b = float(((1 - pb) * yy).sum())
        tp += t
        fp += a
        fn += b
        rows.append(dict(name=ds.names[i], tp=t, fp=a, fn=b,
                         iou=t / (t + a + b + 1e-9),
                         f1=2 * t / (2 * t + a + b + 1e-9)))
        if keep_preds:
            preds[ds.names[i]] = pb[0].cpu().numpy().astype(np.uint8)
    micro = dict(iou=tp / (tp + fp + fn + 1e-9),
                 f1=2 * tp / (2 * tp + fp + fn + 1e-9),
                 precision=tp / (tp + fp + 1e-9),
                 recall=tp / (tp + fn + 1e-9),
                 mean_img_iou=float(np.mean([r["iou"] for r in rows])),
                 n=len(ds))
    return micro, pd.DataFrame(rows), preds


def _atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def run_experiment(run_id, train_sources, tests, seed=0, epochs=20, bs=16,
                   lr=3e-4, encoder="resnet34", scale_aug=None):
    import segmentation_models_pytorch as smp
    rd = f"{BASE}/outputs/runs/{run_id}"
    os.makedirs(rd, exist_ok=True)
    rj = f"{rd}/result.json"
    if os.path.exists(rj):
        print(f"[skip] {run_id} already finished")
        return json.load(open(rj))
    set_seed(seed)
    sp = load_splits()
    tr = select(sp, train_sources, "train")
    va = select(sp, train_sources, "val")
    ew = True if encoder.startswith("tu-") else "imagenet"
    model = smp.Unet(encoder, encoder_weights=ew, in_channels=3, classes=1).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda")
    start, best = 0, -1.0
    ck = f"{rd}/ckpt_last.pt"
    if os.path.exists(ck):
        s = torch.load(ck, map_location="cuda")
        model.load_state_dict(s["model"])
        opt.load_state_dict(s["opt"])
        sched.load_state_dict(s["sched"])
        scaler.load_state_dict(s["scaler"])
        start, best = s["epoch"] + 1, s["best"]
        print(f"[resume] {run_id} from epoch {start}")
    loader = DataLoader(CrackDS(tr, True, scale_aug), batch_size=bs, shuffle=True,
                        num_workers=2, drop_last=True, pin_memory=True,
                        persistent_workers=True)
    logp = f"{rd}/log.csv"
    for ep in range(start, epochs):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, y in loader:
            x = x.cuda(non_blocking=True)
            y = y.cuda(non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                lg = model(x)
            loss = loss_fn(lg.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item() * x.size(0)
            n += x.size(0)
        sched.step()
        vm, _, _ = evaluate(model, va)
        row = dict(epoch=ep, train_loss=round(tot / n, 4), val_iou=round(vm["iou"], 4),
                   val_f1=round(vm["f1"], 4), sec=round(time.time() - t0, 1))
        new = not os.path.exists(logp)
        with open(logp, "a") as fh:
            if new:
                fh.write(",".join(row.keys()) + "\n")
            fh.write(",".join(str(v) for v in row.values()) + "\n")
        print(row, flush=True)
        if vm["iou"] > best:
            best = vm["iou"]
            _atomic_save({"model": model.state_dict(), "epoch": ep}, f"{rd}/ckpt_best.pt")
        _atomic_save({"model": model.state_dict(), "opt": opt.state_dict(),
                      "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                      "epoch": ep, "best": best}, ck)
    s = torch.load(f"{rd}/ckpt_best.pt", map_location="cuda")
    model.load_state_dict(s["model"])
    result = dict(run_id=run_id, train_sources=train_sources, seed=seed, epochs=epochs,
                  bs=bs, lr=lr, encoder=encoder, scale_aug=scale_aug, best_val_iou=best,
                  best_epoch=s["epoch"], tests={})
    for ds_name, split in tests:
        df = select(sp, [ds_name], split)
        micro, per, preds = evaluate(model, df, keep_preds=True)
        key = f"{ds_name}_{split}"
        result["tests"][key] = micro
        per.to_csv(f"{rd}/per_image_{key}.csv", index=False)
        np.savez_compressed(f"{rd}/preds_{key}.npz", **preds)
        print(key, {k: round(v, 4) if isinstance(v, float) else v for k, v in micro.items()})
    json.dump(result, open(rj, "w"), indent=2)
    return result
