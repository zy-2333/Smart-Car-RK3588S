#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
功能说明
--------
训练一个适用于智能车竞赛寻线场景的轻量 U-Net 二分类语义分割模型（background vs road）。

脚本完成的工作：
1) 读取已整理好的数据集目录（images/train|val, masks/train|val）
2) 执行基础数据增强（翻转、亮度/对比度扰动）
3) 训练轻量 U-Net（Conv + BN + ReLU + ConvTranspose）
4) 保存 best / last 权重与训练日志（CSV）

输出文件：
- BEST_CKPT_PATH：验证集 Dice 最优权重（后续用于导出 ONNX / RKNN）
- LAST_CKPT_PATH：最后一轮权重
- LOG_CSV_PATH：每个 epoch 的指标记录

可修改参数（优先改这里）
------------------------
"""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from model_def import IMAGENET_MEAN, IMAGENET_STD, UNetSmall


# ==============================
# 修改区：路径与训练参数
# ==============================

# 数据集根目录（由 prepare_road_seg_dataset_5_and_7.py 生成）
DATA_ROOT = Path(__file__).resolve().parents[1] / 'data/road_dataset_5_and_7'

# 输出目录
OUTPUT_DIR = Path(__file__).resolve().parents[1] / 'data/artifacts/road_unet_5_and_7_20260704'

# 模型输入尺寸（固定方形）
IMAGE_SIZE = 224

# 训练超参数
EPOCHS = 100
BATCH_SIZE = 8
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 5e-5
NUM_WORKERS = 2
SEED = 42

# 损失权重
BCE_WEIGHT = 0.5
DICE_WEIGHT = 0.5

# 早停（验证指标连续若干轮不提升则停止）
EARLY_STOP_PATIENCE = 30

# 设备：'cuda' 或 'cpu'
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# 数据增强开关
USE_AUG = True

# 推理阈值（评估 Dice/IoU 时使用）
THRESHOLD = 0.5

# 模型宽度（越大容量越强，速度/显存占用也会更高）
MODEL_BASE = 48


BEST_CKPT_PATH = OUTPUT_DIR / 'best_model.pth'
LAST_CKPT_PATH = OUTPUT_DIR / 'last_model.pth'
LOG_CSV_PATH = OUTPUT_DIR / 'train_log.csv'


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class RoadSegDataset(Dataset):
    """road 二分类分割数据集（背景=0，前景=255）。"""

    def __init__(self, image_dir: Path, mask_dir: Path, image_size: int, train_mode: bool) -> None:
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.image_size = image_size
        self.train_mode = train_mode

        self.image_paths: List[Path] = sorted(
            [p for p in image_dir.iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png'}]
        )
        if len(self.image_paths) == 0:
            raise RuntimeError(f'未找到图像: {image_dir}')

    def __len__(self) -> int:
        return len(self.image_paths)

    def _augment(self, img: np.ndarray, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if not USE_AUG or not self.train_mode:
            return img, mask

        if random.random() < 0.5:
            img = cv2.flip(img, 1)
            mask = cv2.flip(mask, 1)

        if random.random() < 0.2:
            img = cv2.flip(img, 0)
            mask = cv2.flip(mask, 0)

        if random.random() < 0.6:
            alpha = random.uniform(0.8, 1.2)
            beta = random.uniform(-20, 20)
            img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

        if random.random() < 0.5:
            hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
            hsv[..., 1] *= random.uniform(0.8, 1.25)
            hsv[..., 2] *= random.uniform(0.8, 1.2)
            hsv[..., 0] = (hsv[..., 0] + random.uniform(-10, 10)) % 180
            hsv[..., 1] = np.clip(hsv[..., 1], 0, 255)
            hsv[..., 2] = np.clip(hsv[..., 2], 0, 255)
            img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

        if random.random() < 0.35:
            k = random.choice([3, 5])
            img = cv2.GaussianBlur(img, (k, k), sigmaX=0)

        if random.random() < 0.35:
            noise = np.random.normal(0, 6, img.shape).astype(np.float32)
            img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        if random.random() < 0.35:
            h, w = img.shape[:2]
            angle = random.uniform(-7.0, 7.0)
            scale = random.uniform(0.95, 1.05)
            tx = random.uniform(-0.03 * w, 0.03 * w)
            ty = random.uniform(-0.03 * h, 0.03 * h)
            m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
            m[:, 2] += [tx, ty]
            img = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
            mask = cv2.warpAffine(mask, m, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)

        return img, mask

    def __getitem__(self, idx: int):
        img_path = self.image_paths[idx]
        stem = img_path.stem
        mask_path = self.mask_dir / f'{stem}.png'
        if not mask_path.exists():
            raise FileNotFoundError(f'缺少对应掩码: {mask_path}')

        image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError(f'读取图像失败: {img_path}')
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise RuntimeError(f'读取掩码失败: {mask_path}')

        image = cv2.resize(image, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)

        image, mask = self._augment(image, mask)

        image = image.astype(np.float32) / 255.0
        image = (image - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(IMAGENET_STD, dtype=np.float32)
        image = np.transpose(image, (2, 0, 1))

        mask = (mask > 127).astype(np.float32)
        mask = np.expand_dims(mask, axis=0)

        return torch.from_numpy(image), torch.from_numpy(mask)


class BCEDiceLoss(nn.Module):
    def __init__(self, bce_w: float = 0.5, dice_w: float = 0.5) -> None:
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.bce_w = bce_w
        self.dice_w = dice_w

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)

        probs = torch.sigmoid(logits)
        probs = probs.view(probs.size(0), -1)
        targets = targets.view(targets.size(0), -1)

        intersection = (probs * targets).sum(dim=1)
        dice = (2.0 * intersection + 1e-6) / (probs.sum(dim=1) + targets.sum(dim=1) + 1e-6)
        dice_loss = 1.0 - dice.mean()

        return self.bce_w * bce_loss + self.dice_w * dice_loss


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: str) -> Tuple[float, float, float]:
    model.eval()

    total_loss = 0.0
    total_dice = 0.0
    total_iou = 0.0
    criterion = BCEDiceLoss(BCE_WEIGHT, DICE_WEIGHT)

    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, masks)
        total_loss += float(loss.item())

        probs = torch.sigmoid(logits)
        preds = (probs > THRESHOLD).float()

        inter = (preds * masks).sum(dim=(1, 2, 3))
        union = (preds + masks - preds * masks).sum(dim=(1, 2, 3))
        dice = (2 * inter + 1e-6) / (preds.sum(dim=(1, 2, 3)) + masks.sum(dim=(1, 2, 3)) + 1e-6)
        iou = (inter + 1e-6) / (union + 1e-6)

        total_dice += float(dice.mean().item())
        total_iou += float(iou.mean().item())

    n = len(loader)
    return total_loss / n, total_dice / n, total_iou / n


def train() -> None:
    seed_everything(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_ds = RoadSegDataset(
        image_dir=DATA_ROOT / 'images' / 'train',
        mask_dir=DATA_ROOT / 'masks' / 'train',
        image_size=IMAGE_SIZE,
        train_mode=True,
    )
    val_ds = RoadSegDataset(
        image_dir=DATA_ROOT / 'images' / 'val',
        mask_dir=DATA_ROOT / 'masks' / 'val',
        image_size=IMAGE_SIZE,
        train_mode=False,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE == 'cuda'),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE == 'cuda'),
    )

    model = UNetSmall(in_channels=3, out_channels=1, base=MODEL_BASE).to(DEVICE)
    criterion = BCEDiceLoss(BCE_WEIGHT, DICE_WEIGHT)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_dice = -1.0
    no_improve = 0

    with LOG_CSV_PATH.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'train_loss', 'val_loss', 'val_dice', 'val_iou', 'lr'])

        for epoch in range(1, EPOCHS + 1):
            model.train()
            running_loss = 0.0

            for images, masks in train_loader:
                images = images.to(DEVICE, non_blocking=True)
                masks = masks.to(DEVICE, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                logits = model(images)
                loss = criterion(logits, masks)
                loss.backward()
                optimizer.step()

                running_loss += float(loss.item())

            train_loss = running_loss / max(1, len(train_loader))
            val_loss, val_dice, val_iou = evaluate(model, val_loader, DEVICE)
            scheduler.step()
            lr = optimizer.param_groups[0]['lr']

            writer.writerow([epoch, f'{train_loss:.6f}', f'{val_loss:.6f}', f'{val_dice:.6f}', f'{val_iou:.6f}', f'{lr:.8f}'])
            f.flush()

            print(
                f'[Epoch {epoch:03d}] '
                f'train_loss={train_loss:.4f} val_loss={val_loss:.4f} '
                f'val_dice={val_dice:.4f} val_iou={val_iou:.4f} lr={lr:.7f}'
            )

            ckpt = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_dice': val_dice,
                'val_iou': val_iou,
                'image_size': IMAGE_SIZE,
                'model_base': MODEL_BASE,
            }

            if val_dice > best_dice:
                best_dice = val_dice
                no_improve = 0
                torch.save(ckpt, BEST_CKPT_PATH)
                print(f'  -> 保存 best 模型: {BEST_CKPT_PATH} (Dice={best_dice:.4f})')
            else:
                no_improve += 1

            if no_improve >= EARLY_STOP_PATIENCE:
                print(f'早停触发：{EARLY_STOP_PATIENCE} 轮未提升。')
                break

    torch.save({'model_state_dict': model.state_dict(), 'image_size': IMAGE_SIZE, 'model_base': MODEL_BASE}, LAST_CKPT_PATH)

    print('\n[训练完成]')
    print(f'best: {BEST_CKPT_PATH}')
    print(f'last: {LAST_CKPT_PATH}')
    print(f'log : {LOG_CSV_PATH}')

    # 写完成标记文件，方便外部检测训练是否结束
    DONE_FLAG = OUTPUT_DIR / 'TRAINING_DONE.flag'
    DONE_FLAG.write_text(
        f'training completed\nbest_dice={best_dice:.4f}\nbest_ckpt={BEST_CKPT_PATH}\n',
        encoding='utf-8',
    )
    print(f'\n{"="*60}')
    print(f'  ✅  训练已完成！标记文件: {DONE_FLAG}')
    print(f'  ✅  最佳 Dice: {best_dice:.4f}')
    print(f'{"="*60}')


if __name__ == '__main__':
    train()
