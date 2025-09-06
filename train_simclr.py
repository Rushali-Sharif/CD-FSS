# =========================================================
# Robust SimCLR pretraining (Kaggle-friendly, prints only)
# =========================================================
# - Mixed precision on GPU (16-mixed), TF32 enabled
# - Channels-last tensors for faster convs
# - Fast dataloaders (pin_memory, persistent_workers, prefetch_factor)
# - Plain print() logging every N steps + epoch summaries
# - Checkpoints: Lightning ckpts + raw encoder weights snapshots
# - Clean CPU fallback (fixes "devices must be int > 0" error)
# =========================================================

import os
import math
import time
import random
import glob
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.utils.data as data

import torchvision
from torchvision import transforms
from PIL import Image

# Lightning (install on Kaggle if missing)
try:
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
except ModuleNotFoundError as e:
    raise RuntimeError(
        "Please install pytorch-lightning. On Kaggle: "
        "!pip -q install pytorch-lightning==2.4.0"
    )

# -------------------------
# Global speed knobs
# -------------------------
torch.backends.cudnn.benchmark = True                        # better convolution algos search
torch.set_float32_matmul_precision("high")                   # allow TF32 matmul on Ampere+

# -------------------------
# Repro & tiny utils
# -------------------------
def seed_all(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PL_GLOBAL_SEED"] = str(seed)

seed_all(42)

def human_int(n):  # 123_456 -> "123,456"
    return f"{n:,}"

# -------------------------
# Data
# -------------------------
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

def list_images_recursive(root: str, exts: Tuple[str, ...] = IMG_EXTS) -> List[str]:
    files = []
    for ext in exts:
        files.extend(glob.glob(os.path.join(root, "**", f"*{ext}"), recursive=True))
    return sorted(files)

class ContrastiveTransformations:
    def __init__(self, base_transforms, n_views=2):
        self.base_transforms = base_transforms
        self.n_views = n_views
    def __call__(self, img):
        views = [self.base_transforms(img) for _ in range(self.n_views)]
        return torch.stack(views, dim=0)  # (V, C, H, W)

class UnlabeledImageDataset(data.Dataset):
    def __init__(self, root_dir: str, transform=None, recursive=True):
        self.root_dir = root_dir
        self.transform = transform
        if recursive:
            self.image_paths = list_images_recursive(root_dir)
        else:
            self.image_paths = [
                os.path.join(root_dir, f)
                for f in os.listdir(root_dir)
                if f.lower().endswith(IMG_EXTS)
            ]
        if len(self.image_paths) == 0:
            raise FileNotFoundError(f"No images found under: {root_dir}")
    def __len__(self):
        return len(self.image_paths)
    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        if self.transform is None:
            x = transforms.ToTensor()(img).unsqueeze(0)
            return x, 0
        return self.transform(img), 0

def make_simclr_transforms(image_size=96):
    # For GaussianBlur kernel, ensure odd and >=3
    k = max(3, int(round(image_size * 0.1)) | 1)
    return transforms.Compose([
        transforms.RandomResizedCrop(size=image_size, scale=(0.2, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomApply([transforms.ColorJitter(0.4,0.4,0.4,0.1)], p=0.8),
        transforms.RandomGrayscale(p=0.2),
        transforms.GaussianBlur(kernel_size=k),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5,0.5,0.5), std=(0.5,0.5,0.5)),
    ])

# -------------------------
# SimCLR Lightning module
# -------------------------
class SimCLRModule(pl.LightningModule):
    """
    torchvision ResNet backbone + MLP projector (z normalized).
    Input: (B, 2, C, H, W) -> loss
    """
    def __init__(
        self,
        base_model: str = "resnet18",
        out_dim: int = 128,
        lr: float = 5e-4,
        weight_decay: float = 1e-4,
        temperature: float = 0.1,
        max_epochs: int = 200,
        print_every: int = 50,
        channels_last: bool = True,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.print_every = int(print_every)
        self.channels_last = bool(channels_last)

        # Encoder
        self.encoder = torchvision.models.__dict__[base_model](weights=None)
        dim_mlp = self.encoder.fc.in_features
        self.encoder.fc = nn.Identity()

        # Projector (2-layer MLP)
        self.projector = nn.Sequential(
            nn.Linear(dim_mlp, dim_mlp),
            nn.ReLU(inplace=True),
            nn.Linear(dim_mlp, out_dim),
        )

        # example input (for tracing shapes)
        self.example_input_array = torch.randn(2, 3, 96, 96)

        # local state
        self._last_print = time.time()

    def forward(self, x):
        # Standard torchvision ResNet forward to pooled features
        e = self.encoder
        x = e.conv1(x); x = e.bn1(x); x = e.relu(x); x = e.maxpool(x)
        x = e.layer1(x); x = e.layer2(x); x = e.layer3(x); x = e.layer4(x)
        pooled = torch.flatten(F.adaptive_avg_pool2d(x, (1,1)), 1)
        z = self.projector(pooled)
        return F.normalize(z, dim=1)

    def _nt_xent(self, batch, mode="train"):
        imgs, _ = batch  # (B, 2, C, H, W)
        B, V, C, H, W = imgs.shape
        assert V == 2, "SimCLR expects exactly 2 views."

        x1 = imgs[:, 0].contiguous()
        x2 = imgs[:, 1].contiguous()

        # channels-last for speed
        if self.channels_last:
            x1 = x1.to(memory_format=torch.channels_last, non_blocking=True)
            x2 = x2.to(memory_format=torch.channels_last, non_blocking=True)

        z1 = self.forward(x1)
        z2 = self.forward(x2)

        # 2B x 2B similarity
        z = torch.cat([z1, z2], dim=0)
        sim = torch.matmul(z, z.T) / self.hparams.temperature

        # mask out self-similarity
        eye = torch.eye(2 * B, dtype=torch.bool, device=sim.device)
        sim.masked_fill_(eye, -9e15)

        # positives are off-diagonals (i, i+B) and (i+B, i)
        pos = torch.cat([torch.diag(sim, B), torch.diag(sim, -B)], dim=0)  # (2B,)
        denom = torch.logsumexp(sim, dim=1)                                # (2B,)
        loss = (-pos + denom).mean()

        # pos rank metrics (quick health check)
        with torch.no_grad():
            pos_idx = (torch.arange(2 * B, device=sim.device) + B) % (2 * B)
            row_sorted = sim.argsort(dim=1, descending=True)
            ranks = (row_sorted == pos_idx.unsqueeze(1)).nonzero(as_tuple=False)[:, 1]
            acc_top1 = (ranks == 0).float().mean()
            acc_top5 = (ranks < 5).float().mean()
            mean_rank = (1 + ranks.float().mean())

        # log for Lightning (not shown in bar; just for history)
        self.log(f"{mode}_loss", loss, on_step=False, on_epoch=True, prog_bar=False)
        self.log(f"{mode}_acc_top1", acc_top1, on_step=False, on_epoch=True, prog_bar=False)
        self.log(f"{mode}_acc_top5", acc_top5, on_step=False, on_epoch=True, prog_bar=False)
        self.log(f"{mode}_acc_mean_pos", mean_rank, on_step=False, on_epoch=True, prog_bar=False)

        # plain terminal print (every N steps)
        if mode == "train" and (self.global_step % self.print_every == 0):
            now = time.time()
            if now - self._last_print > 0.5:  # throttle a bit
                print(
                    f"[step {self.global_step:>6}] "
                    f"loss={loss.item():.4f} | top1={acc_top1.item():.3f} | top5={acc_top5.item():.3f}",
                    flush=True
                )
                self._last_print = now
        return loss

    def training_step(self, batch, batch_idx):
        return self._nt_xent(batch, mode="train")

    def validation_step(self, batch, batch_idx):
        return self._nt_xent(batch, mode="val")

    def configure_optimizers(self):
        opt = optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
        sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.hparams.max_epochs, eta_min=self.hparams.lr/50)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "interval": "epoch"}}

    # Save raw encoder weights every N epochs (snapshot for downstream)
    def on_train_epoch_end(self):
        epoch = self.current_epoch + 1
        if hasattr(self.hparams, "save_encoder_every") and self.hparams.save_encoder_every:
            if epoch % int(self.hparams.save_encoder_every) == 0:
                ckpt_dir = getattr(self.hparams, "ckpt_dir", "./simclr_ckpts")
                os.makedirs(ckpt_dir, exist_ok=True)
                out = os.path.join(ckpt_dir, f"encoder_epoch{epoch:03d}.pth")
                torch.save(self.encoder.state_dict(), out)
                print(f"[epoch {epoch:03d}] Saved encoder snapshot → {out}", flush=True)

# -------------------------
# Trainer / runner
# -------------------------
def _parse_devices_wrt_accelerator(devices, accelerator) -> int | list[int]:
    """Ensures devices is valid for PL given the accelerator."""
    if accelerator == "cpu":
        # CPUAccelerator expects int > 0
        if devices is None or devices == "auto":
            return 1
        if isinstance(devices, int):
            return max(1, devices)
        raise TypeError("On CPU, `devices` must be an int > 0.")
    else:
        # GPU: allow "auto" or int/list
        if devices is None or devices == "auto":
            return min(1, torch.cuda.device_count()) or 1
        return devices

def build_dataloaders(
    root: str,
    batch_size: int,
    image_size: int = 96,
    num_workers: int | None = None,
):
    tfm = ContrastiveTransformations(make_simclr_transforms(image_size), n_views=2)
    ds_all = UnlabeledImageDataset(root, transform=tfm, recursive=True)
    # 90/10 split
    n_val = max(1, int(0.1 * len(ds_all)))
    n_train = len(ds_all) - n_val
    train_ds, val_ds = data.random_split(ds_all, [n_train, n_val], generator=torch.Generator().manual_seed(42))

    if num_workers is None:
        num_workers = min(8, os.cpu_count() or 2)

    # DataLoader perf options
    train_loader = data.DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
    )
    val_loader = data.DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=4,
    )
    return train_loader, val_loader, len(train_ds), len(val_ds)

def find_last_ckpt(ckpt_dir: str) -> str | None:
    last = os.path.join(ckpt_dir, "last.ckpt")
    if os.path.isfile(last):
        return last
    # fallback: pick the newest .ckpt
    cands = sorted(glob.glob(os.path.join(ckpt_dir, "*.ckpt")))
    return cands[-1] if cands else None

def train_simclr_with_prints(
    unlabeled_root: str,
    batch_size: int = 192,
    max_epochs: int = 10,
    base_model: str = "resnet18",
    out_dim: int = 128,
    image_size: int = 96,
    devices: int | str = "auto",      # "auto" or int (Kaggle usually 1 GPU)
    precision: str | int = "16-mixed",# GPU: "16-mixed"; CPU: "32-true"
    accumulate: int = 1,              # grad accumulation
    ckpt_dir: str = "/kaggle/working/simclr_ckpts",
    save_encoder_every: int = 5,      # also saved on epoch end
    resume_last: bool = True,
    print_every: int = 50,
):
    use_cuda = torch.cuda.is_available()
    accelerator = "gpu" if use_cuda else "cpu"
    devices_final = _parse_devices_wrt_accelerator(devices, accelerator)

    # Data
    train_loader, val_loader, ntr, nva = build_dataloaders(
        unlabeled_root, batch_size=batch_size, image_size=image_size
    )
    print(f"[Data] train: {human_int(ntr)} | val: {human_int(nva)} | batch={batch_size} | size={image_size}px", flush=True)

    # Model
    model = SimCLRModule(
        base_model=base_model,
        out_dim=out_dim,
        lr=5e-4,
        weight_decay=1e-4,
        temperature=0.1,
        max_epochs=max_epochs,
        print_every=print_every,
        channels_last=True,
    )
    # save snapshots config into hparams
    model.hparams.ckpt_dir = ckpt_dir
    model.hparams.save_encoder_every = save_encoder_every

    # Optional: torch.compile (PyTorch 2.x) — safe fallback if not supported
    try:
        model = torch.compile(model, mode="reduce-overhead", fullgraph=False)
        print("[Compile] torch.compile enabled.", flush=True)
    except Exception:
        print("[Compile] torch.compile not available; continuing without.", flush=True)

    os.makedirs(ckpt_dir, exist_ok=True)

    # Callbacks
    ckpt_cb = ModelCheckpoint(
        dirpath=ckpt_dir,
        filename="epoch{epoch:03d}-val_loss{val_loss:.4f}",
        save_top_k=3,
        monitor="val_loss",
        mode="min",
        save_last=True,
        save_weights_only=False,
        every_n_epochs=1,
    )
    lr_cb = LearningRateMonitor(logging_interval="epoch")

    # Trainer
    trainer = pl.Trainer(
        max_epochs=max_epochs,
        accelerator=accelerator,
        devices=devices_final,
        precision=(precision if use_cuda else "32-true"),
        default_root_dir=ckpt_dir,
        enable_checkpointing=True,
        callbacks=[ckpt_cb, lr_cb],
        logger=False,                    # no TensorBoard; keep terminal clean
        enable_progress_bar=False,       # we print ourselves
        log_every_n_steps=max(1, print_every),
        accumulate_grad_batches=max(1, int(accumulate)),
        gradient_clip_val=1.0,
        deterministic=False,             # allow cudnn.benchmark to work
    )

    # Resume?
    ckpt_path = None
    if resume_last:
        ckpt_path = find_last_ckpt(ckpt_dir)
        if ckpt_path:
            print(f"[Resume] Resuming from: {ckpt_path}", flush=True)

    # Fit
    trainer.fit(model, train_loader, val_loader, ckpt_path=ckpt_path)

    # Save final raw encoder snapshot
    enc_out = os.path.join(ckpt_dir, "encoder_final.pth")
    torch.save(model.encoder.state_dict(), enc_out)
    print(f"[Done] Saved final encoder → {enc_out}", flush=True)

    return model, enc_out

# =========================
# Usage (edit your paths)
# =========================
if __name__ == "__main__":
    # Point to your 450k multi-domain dataset root
    # (supports nested subfolders)
    unlabeled_root = "/kaggle/input/simclr-multidomain-dataset/SimCLR_train_unlabeled"

    # Choose a batch that fits your GPU. If OOM, lower `batch_size` or increase `accumulate`.
    model, encoder_path = train_simclr_with_prints(
        unlabeled_root=unlabeled_root,
        batch_size=192,           # try 192 on T4; reduce if OOM (e.g., 128/96)
        max_epochs=100,            # bump when you have time quota
        base_model="resnet18",    # can use resnet50 if budget allows
        out_dim=128,
        image_size=96,            # 96px keeps memory in check; higher if you can
        devices="auto",           # GPU if available; CPU fallback handled
        precision="16-mixed",     # AMP on GPU
        accumulate=1,             # e.g., set to 4 for effective batch = 192*4
        ckpt_dir="/kaggle/working/simclr_ckpts",
        save_encoder_every=2,     # snapshots every 2 epochs
        resume_last=True,
        print_every=100,          # step print interval
    )
