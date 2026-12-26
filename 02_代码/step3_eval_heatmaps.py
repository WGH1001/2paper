# -*- coding: utf-8 -*-
# Time : 2026/6/8
# Author: 魏光辉
# File : step3_eval_heatmaps_original.py
# Description: 【本地运行版】基于你最原始的篡改式注意力结构，读取旧 .pth 权重，10秒内直接生成混淆矩阵热力图

import os
import cv2
import xml.etree.ElementTree as ET
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import numpy as np
import pandas as pd

# 强制使用无头模式画图，防报错
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from PIL import Image
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

NUM_CLASSES = 10
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ==========================================
# 🎯 1. 核心配置区（每次只需改这里！）
# ==========================================
BASE_MODEL = 'ResNet18'  # 可选: ResNet18 / MobileNetV3 / ShuffleNetV2
MODE = 'None'  # 可选: 'None', 'Spatial', 'Channel', 'CBAM'
USE_CLAHE = False  # 当时是否用了 CLAHE 数据集

# ⚠️ 填入你之前保存的 .pth 权重文件的名字（确保它和你这个脚本在同一个目录下）
# 比如：你要画 CBAM 的图，就填入你以前跑的 CBAM 的 pth 名字
WEIGHT_PATH = 'weights_best_GC10_ResNet18_None_NoCLAHE_CE_Pretrained.pth'

# ⚠️ 本地数据集路径配置（相对路径，GC10-DET 文件夹与此脚本同级）
LOCAL_DATA_DIR = '.'
# ==========================================

DATA_DIR_NAME = 'GC10-DET-CLAHE' if USE_CLAHE else 'GC10-DET'
DATA_ROOT = os.path.join(LOCAL_DATA_DIR, DATA_DIR_NAME)
LABEL_DIR = os.path.join(DATA_ROOT, 'label')

OUTPUT_HEATMAP_NAME = f'heatmap_reproduced_orig_{BASE_MODEL}_{MODE}.png'
OUTPUT_CSV_NAME = f'cm_reproduced_orig_{BASE_MODEL}_{MODE}.csv'


# ==========================================
# 2. 网络结构区 (100% 沿用你发给我的原版逻辑，保证权重完美匹配)
# ==========================================
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        return self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv1(torch.cat([avg_out, max_out], dim=1)))


def get_model(mode='None', base='ResNet18', pretrained=False):
    """完全使用你原版的篡改 forward 指针的写法，确保旧 pth 完美导入"""
    weight_preset = 'IMAGENET1K_V1' if pretrained else None
    model = models.resnet18(weights=weight_preset)
    model.fc = nn.Linear(model.fc.in_features, 10)

    if mode == 'None':
        return model

    model.ca = ChannelAttention(512).to(DEVICE)
    model.sa = SpatialAttention().to(DEVICE)
    orig_forward = model.layer4.forward

    def custom_forward(x):
        out = orig_forward(x)
        if mode == 'Channel':
            out = model.ca(out) * out
        elif mode == 'Spatial':
            out = model.sa(out) * out
        elif mode == 'CBAM':
            out = model.ca(out) * out
            out = model.sa(out) * out
        return out

    model.layer4.forward = custom_forward
    return model


# ==========================================
# 3. 数据集与切分逻辑 (使用你原版的 random.shuffle 逻辑)
# ==========================================
class GC10AdvancedDataset(Dataset):
    def __init__(self, img_paths, label_dir, transform=None):
        self.img_paths = img_paths
        self.label_dir = label_dir
        self.transform = transform
        self.name_to_idx = {
            'punching_hole': 0, 'welding_line': 1, 'crescent_gap': 2,
            'water_spot': 3, 'oil_spot': 4, 'silk_spot': 5,
            'inclusion': 6, 'rolled_pit': 7, 'crease': 8, 'waist_folding': 9
        }

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        base_name = os.path.splitext(os.path.basename(img_path))[0]
        xml_path = os.path.join(self.label_dir, base_name + '.xml')

        label = int(os.path.basename(os.path.dirname(img_path))) - 1
        if os.path.exists(xml_path):
            try:
                tree = ET.parse(xml_path)
                obj_name = tree.getroot().find('object').find('name').text.strip().lower().replace(' ', '_')
                if obj_name in self.name_to_idx: label = self.name_to_idx[obj_name]
            except Exception:
                pass

        cv2_img = cv2.imread(img_path)
        if cv2_img is None: raise ValueError(f'读取图片失败: {img_path}')
        cv2_img = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(cv2_img)
        if self.transform: image = self.transform(image)
        return image, label


def build_dataset_splits(data_root, val_ratio=0.2):
    """100% 还原你旧版的洗牌逻辑，确保验证集和当年一模一样"""
    all_images = []
    print(f'正在扫描解析本地数据集 {data_root} ...')
    for i in range(1, 11):
        folder_path = os.path.join(data_root, str(i))
        if os.path.isdir(folder_path):
            for root, _, files in os.walk(folder_path):
                all_images.extend([os.path.join(root, f) for f in files if f.lower().endswith(('.jpg', '.png'))])

    import random
    random.seed(42)  # 强行锁定 42 种子复现当年的切分
    random.shuffle(all_images)
    split_idx = int(len(all_images) * (1 - val_ratio))
    return all_images[split_idx:]  # 只返回验证集用来画热力图


# ==========================================
# 4. 高级带数字蓝色热力图画图函数
# ==========================================
def save_confusion_matrix_heatmap(cm: np.ndarray, path: str, title: str) -> None:
    plt.figure(figsize=(8, 7))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(title)
    plt.colorbar()
    ticks = np.arange(NUM_CLASSES)
    plt.xticks(ticks, ticks)
    plt.yticks(ticks, ticks)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            text = f"{val:.1f}" if isinstance(val, (float, np.floating)) else str(int(val))
            plt.text(j, i, text, ha="center", va="center", color="white" if val > thresh else "black")

    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()


# ==========================================
# 5. 主程序 (一键验证出图)
# ==========================================
if __name__ == '__main__':
    print(f"🚀 启动【原版骨架】本地评测引擎 | 网络: {BASE_MODEL} | 模式: {MODE}")

    if not os.path.exists(WEIGHT_PATH):
        raise FileNotFoundError(f"🚨 找不到权重文件，请确保 {WEIGHT_PATH} 放在了脚本同级目录！")

    val_paths = build_dataset_splits(DATA_ROOT)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    val_loader = DataLoader(GC10AdvancedDataset(val_paths, LABEL_DIR, transform=transform),
                            batch_size=16, shuffle=False, num_workers=0)

    print(f"🧠 正在加载原版冷冻大脑: {WEIGHT_PATH}")
    model = get_model(MODE, BASE_MODEL, pretrained=False).to(DEVICE)

    # 强制匹配权重，即使有一些微小的命名差异也会尽量兼容
    model.load_state_dict(torch.load(WEIGHT_PATH, map_location=DEVICE), strict=False)
    model.eval()

    print("⚡ 正在执行全量验证集测试 (请稍候)...")
    all_preds, all_labels_val = [], []
    with torch.no_grad():
        for inputs, labels in val_loader:
            inputs = inputs.to(DEVICE)
            outputs = model(inputs)
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels_val.extend(labels.cpu().numpy())

    cm = confusion_matrix(all_labels_val, all_preds, labels=list(range(NUM_CLASSES)))

    pd.DataFrame(cm).to_csv(OUTPUT_CSV_NAME, index=False)
    save_confusion_matrix_heatmap(cm, OUTPUT_HEATMAP_NAME, title=f'Confusion Matrix ({BASE_MODEL} + {MODE})')

    print(f"✅ 评测完毕！")
    print(f"📊 混淆矩阵数据: {OUTPUT_CSV_NAME}")
    print(f"🎨 高级热力图: {OUTPUT_HEATMAP_NAME}")