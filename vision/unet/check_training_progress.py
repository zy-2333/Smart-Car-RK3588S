#!/usr/bin/env python3
"""Check train_log.csv and print progress. Exits 0 if training done, 1 if still running."""
import csv
from pathlib import Path

LOG = Path(__file__).resolve().parents[0] / 'data/artifacts/road_unet_5_and_7_20260704/train_log.csv'
DONE = Path(__file__).resolve().parents[0] / 'data/artifacts/road_unet_5_and_7_20260704/TRAINING_DONE.flag'

if DONE.exists():
    print('训练已完成')
    with open(DONE) as f: print(f.read())
    exit(0)

if not LOG.exists():
    print('尚未开始或日志不存在')
    exit(1)

with open(LOG) as f:
    reader = list(csv.DictReader(f))

if not reader:
    print('训练日志为空')
    exit(1)

last = reader[-1]
epoch = int(last['epoch'])
dice = float(last['val_dice'])
loss = float(last['train_loss'])
val_loss = float(last['val_loss'])

# Calculate trend (last 3 epochs)
if len(reader) >= 3:
    dice_old = float(reader[-3]['val_dice'])
    trend = '↑' if dice > dice_old else ('↓' if dice < dice_old else '→')
else:
    trend = '·'

print(f'[Epoch {epoch:03d}] train_loss={loss:.4f} val_loss={val_loss:.4f} val_dice={dice:.4f} {trend}')

exit(1)
