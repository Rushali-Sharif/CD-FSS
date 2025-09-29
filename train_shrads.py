# =========================
# Robust SimCLR (Kaggle + WebDataset)
# - Uses fixed steps/epoch for stable schedules/checkpoints
# - Deterministic, AMP, gradient clipping
# - Saves every 10 epochs (PL ckpt + raw encoder)
# =========================

# Install runtime deps (stock Pillow; no Pillow-SIMD to avoid ABI issues)


import os, glob, random
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

import torchvision
import torchvision.models as models
import torchvision.transforms.v2 as T
from torchvision.transforms import InterpolationMode

from PIL import Image
import webdataset as wds

import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor

# -----------------
# Config (EDIT if needed)
# -----------------
DATA_ROOT = "/kaggle/input/simclr-shards/simcl_shards"   # <- your dataset path
CKPT_DIR  = "/kaggle/working/simclr_checkpoints"

BATCH_SIZE        = 512
IMG_SIZE          = 256
NUM_WORKERS       = max(8, (os.cpu_count() or 8))
MAX_EPOCHS        = 200
STEPS_PER_EPOCH   = 2000     # ~epoch length; tune to roughly one pass over data
VAL_STEPS         = 200      # quick sanity validation
ACCUM_STEPS       = 1        # set >1 to increase effective batch (e.g., 2 or 4)
GRAD_CLIP_VAL     = 1.0
USE_AMP           = True
BASE_LR           = 5e-4
WEIGHT_DECAY      = 1e-4
TEMPERATURE       = 0.1
SEED              = 42
SHUFFLE_SAMPLES   = 4000     # per-sample shuffle buffer in WebDataset

# -----------------
# Repro / determinism
# -----------------
def seed_all(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PL_GLOBAL_SEED"] = str(seed)
    # Deterministic cuDNN for reproducibility
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------
# Shard URLs (explicit paths from your dataset)
# -----------------
TRAIN_URLS = sorted(glob.glob(os.path.join(DATA_ROOT, "train/**/*.tar"), recursive=True))
VAL_URLS   = sorted(glob.glob(os.path.join(DATA_ROOT, "val/**/*.tar"),   recursive=True))

print(f"Found shards → train={len(TRAIN_URLS)}, val={len(VAL_URLS)}")
if not TRAIN_URLS or not VAL_URLS:
    raise FileNotFoundError(
        "No .tar shards found. Ensure your Kaggle dataset is attached and contains:\n"
        "/kaggle/input/simclr-shards/simcl_shards/train/**/*.tar and val/**/*.tar"
    )
print("Sample train shard:", TRAIN_URLS[0])

# -----------------
# Transforms (v2 API; no ToTensor deprecation)
# -----------------
def make_simclr_transform(size=256):
    return T.Compose([
        T.RandomResizedCrop(size, scale=(0.2, 1.0), antialias=True),
        T.RandomHorizontalFlip(0.5),
        T.ColorJitter(0.4, 0.4, 0.4, 0.1),
        T.RandomGrayscale(0.2),
        T.GaussianBlur(kernel_size=23, sigma=(0.1, 2.0)),
        T.ToImage(),
        T.ToDtype(torch.float32, scale=True),
        # IMPORTANT: keep the same normalization for downstream use
        T.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

class TwoViews(torch.nn.Module):
    """Return two independently augmented views: (2, C, H, W)"""
    def __init__(self, t): 
        super().__init__()
        self.t=t
    def forward(self, img):
        v1 = self.t(img)
        v2 = self.t(img)
        return torch.stack([v1, v2], dim=0)

def make_wds_loader(urls: List[str], batch_size=512, workers=12, size=256, shuffle_samples=4000):
    """
    Build a WebDataset loader from an explicit list of shard URLs.
    Yields dicts: {'x': (B,2,C,H,W), 'y': (B,)} with y=0 (dummy).
    """
    t = TwoViews(make_simclr_transform(size))
    pipeline = (
        wds.WebDataset(urls, resampled=True)      # infinite stream with shard-level shuffle
        .shuffle(200)                              # shuffle shard order
        .decode("pil")
        .to_tuple("jpg;png;webp")                  # accept these inside shards
        .shuffle(shuffle_samples)                  # sample-level shuffle buffer
        .map_tuple(t)                              # -> (2,C,H,W)
        .map(lambda views: (views, 0))             # add dummy label
        .batched(batch_size, partial=False)        # dataset-level batching
    )
    def collate_fn(batch):
        views = torch.stack([s[0] for s in batch], dim=0)  # (B,2,C,H,W)
        labels = torch.zeros(views.size(0), dtype=torch.long)
        return {"x": views, "y": labels}
    return wds.WebLoader(
        pipeline,
        num_workers=workers,
        pin_memory=True,
        prefetch_factor=4,
        persistent_workers=True,
        collate_fn=collate_fn,
    )

train_loader = make_wds_loader(TRAIN_URLS, batch_size=BATCH_SIZE, workers=NUM_WORKERS, size=IMG_SIZE, shuffle_samples=SHUFFLE_SAMPLES)
val_loader   = make_wds_loader(VAL_URLS,   batch_size=BATCH_SIZE, workers=NUM_WORKERS, size=IMG_SIZE, shuffle_samples=SHUFFLE_SAMPLES//2)

# quick sanity
b = next(iter(train_loader))
print("Sanity batch:", "x", tuple(b["x"].shape), "y", tuple(b["y"].shape))  # expect (B,2,3,H,W) and (B,)

# -----------------
# Lightning module (with 3-layer projector option)
# -----------------
class SimCLRModule(pl.LightningModule):
    """
    torchvision ResNet backbone + MLP projector (z normalized).
    Input batch dict: {'x': (B,2,C,H,W), 'y': (B,)}
    """
    def __init__(self,
                 base_model="resnet18",
                 out_dim=128,
                 lr=BASE_LR,
                 weight_decay=WEIGHT_DECAY,
                 temperature=TEMPERATURE,
                 max_epochs=MAX_EPOCHS,
                 ckpt_dir=CKPT_DIR,
                 use_amp=USE_AMP,
                 projector_depth=3):          # 3-layer MLP (SimCLR v2-style)
        super().__init__()
        self.save_hyperparameters()

        # Encoder
        self.encoder = models.__dict__[base_model](weights=None)  # torchvision>=0.15 uses 'weights'
        dim_mlp = self.encoder.fc.in_features
        self.encoder.fc = nn.Identity()

        # Projector (depth=2 or 3)
        if projector_depth == 3:
            self.projector = nn.Sequential(
                nn.Linear(dim_mlp, dim_mlp), nn.ReLU(inplace=True),
                nn.Linear(dim_mlp, dim_mlp), nn.ReLU(inplace=True),
                nn.Linear(dim_mlp, out_dim)
            )
        else:
            self.projector = nn.Sequential(
                nn.Linear(dim_mlp, dim_mlp), nn.ReLU(inplace=True),
                nn.Linear(dim_mlp, out_dim)
            )

        self.example_input_array = torch.randn(2, 3, 96, 96)

    def forward(self, x):
        x = self.encoder.conv1(x); x = self.encoder.bn1(x); x = self.encoder.relu(x); x = self.encoder.maxpool(x)
        x = self.encoder.layer1(x); x = self.encoder.layer2(x); x = self.encoder.layer3(x); x = self.encoder.layer4(x)
        pooled = torch.flatten(F.adaptive_avg_pool2d(x, (1,1)), 1)
        z = self.projector(pooled)
        z = F.normalize(z, dim=1)
        return z

    def _nt_xent(self, batch, mode='train'):
        imgs = batch["x"]                       # (B,2,C,H,W)
        B, V, C, H, W = imgs.shape
        assert V == 2, "Expect exactly 2 views."

        x1 = imgs[:,0].contiguous()
        x2 = imgs[:,1].contiguous()

        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=self.hparams.use_amp and torch.cuda.is_available()):
            z1 = self.forward(x1)
            z2 = self.forward(x2)
            z  = torch.cat([z1, z2], dim=0)            # (2B, D)
            logits = torch.matmul(z, z.T) / self.hparams.temperature

        # remove self-sim on diagonal
        mask = torch.eye(2*B, dtype=torch.bool, device=logits.device)
        logits = logits.masked_fill(mask, -9e15)

        # positives are off-diagonals at +/-B
        pos = torch.cat([torch.diag(logits, B), torch.diag(logits, -B)], dim=0)  # (2B,)
        denom = torch.logsumexp(logits, dim=1)
        loss = (-pos + denom).mean()

        # monitoring metrics
        with torch.no_grad():
            pos_idx = torch.arange(2*B, device=logits.device)
            pos_idx = (pos_idx + B) % (2*B)
            row_sorted = logits.argsort(dim=1, descending=True)
            ranks = (row_sorted == pos_idx.unsqueeze(1)).nonzero(as_tuple=False)[:,1]
            acc_top1 = (ranks == 0).float().mean()
            acc_top5 = (ranks < 5).float().mean()
            mean_rank = (1 + ranks.float().mean())

        self.log(f'{mode}_loss', loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log(f'{mode}_acc_top1', acc_top1, on_step=False, on_epoch=True)
        self.log(f'{mode}_acc_top5', acc_top5, on_step=False, on_epoch=True)
        self.log(f'{mode}_acc_mean_pos', mean_rank, on_step=False, on_epoch=True)
        return loss

    def training_step(self, batch, batch_idx): return self._nt_xent(batch, 'train')
    def validation_step(self, batch, batch_idx): return self._nt_xent(batch, 'val')

    def configure_optimizers(self):
        opt = optim.AdamW(self.parameters(), lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
        # Cosine; if you want warmup, reduce BASE_LR or implement a LambdaLR warmup here
        sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.hparams.max_epochs, eta_min=self.hparams.lr/50)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "interval": "epoch"}}

    def on_train_epoch_end(self):
        # Save raw encoder weights every 10 epochs
        if (self.current_epoch + 1) % 10 == 0:
            os.makedirs(self.hparams.ckpt_dir, exist_ok=True)
            path = os.path.join(self.hparams.ckpt_dir, f"encoder_epoch{self.current_epoch+1}.pth")
            torch.save(self.encoder.state_dict(), path)
            self.print(f"[Checkpoint] Saved encoder → {path}")

# -----------------
# Build model + trainer
# -----------------
os.makedirs(CKPT_DIR, exist_ok=True)

model = SimCLRModule(
    base_model="resnet18",
    out_dim=128,
    lr=BASE_LR,
    weight_decay=WEIGHT_DECAY,
    temperature=TEMPERATURE,
    max_epochs=MAX_EPOCHS,
    ckpt_dir=CKPT_DIR,
    use_amp=USE_AMP,
    projector_depth=3,   # SimCLR v2-style projector
)

callbacks = [
    ModelCheckpoint(
        dirpath=CKPT_DIR,
        filename="epoch{epoch:03d}",
        save_top_k=-1,
        every_n_epochs=10,
        save_weights_only=True
    ),
    LearningRateMonitor(logging_interval='epoch'),
]

trainer = pl.Trainer(
    max_epochs=MAX_EPOCHS,
    accelerator="gpu" if torch.cuda.is_available() else "cpu",
    devices=1,
    default_root_dir=CKPT_DIR,
    log_every_n_steps=50,
    enable_checkpointing=True,
    callbacks=callbacks,
    precision="16-mixed" if torch.cuda.is_available() else "32-true",
    gradient_clip_val=GRAD_CLIP_VAL,
    limit_train_batches=STEPS_PER_EPOCH,
    limit_val_batches=VAL_STEPS,
    accumulate_grad_batches=ACCUM_STEPS,
)

trainer.fit(model, train_loader, val_loader)

print("\nDone. Checkpoints are in:", CKPT_DIR)
print("Files:", os.listdir(CKPT_DIR))
