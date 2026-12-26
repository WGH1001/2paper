# -*- coding = utf-8 -*-
# Time : 2026/5/30
# Author: 魏光辉
# File : step2_gc10_robust_adv.py
# Software: PyCharm

import os
import time
import random
import cv2
import xml.etree.ElementTree as ET
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import precision_recall_fscore_support

# ==========================================
# 🛠️ 1. 核心期刊高阶配置区：上帝控制台 (多种子对抗拉练)3
# ==========================================
BASE_MODEL = 'MobileNetV3'  # 可选: 'ResNet18', 'MobileNetV3', 'ShuffleNetV2'
MODE = 'CBAM'  # 可选: 'None', 'CBAM'
USE_CLAHE = False  # 可选: True, False
LOSS_TYPE = 'CE'  # 可选: 'CE', 'Focal'

EPOCHS = 50
BATCH_SIZE = 16
LEARNING_RATE = 0.001
SEEDS = [42, 3407, 2026]  # 经典三大跨宇宙随机种子，用来算 Mean ± Std

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 🎯 最终确定的高速盘绝对路径（精准指向内层文件夹）
DATA_ROOT = '/home/featurize/work/paper/GC10-DET'
LABEL_DIR = os.path.join(DATA_ROOT, 'label')


# ==========================================
# ⚡ 2. 核心大杀器：多分类自适应 Focal Loss
# ==========================================
class MultiClassFocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(MultiClassFocalLoss, self).__init__()
        self.gamma = gamma
        self.reduction = reduction
        self.alpha = alpha

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        if self.alpha is not None:
            focal_loss = self.alpha[targets] * focal_loss
        if self.reduction == 'mean': return focal_loss.mean()
        return focal_loss.sum()


# ==========================================
# 🧠 3. 创新注意力机制拓扑 (CBAM)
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


def get_model(mode='None', base='ResNet18'):
    """
    大一统多骨架模型装配厂：完美实现跨架构注意力机制属性化挂载与反向传播
    """
    if base == 'ResNet18':
        # 🎯 统一采用 ImageNet 预训练大底座
        model = models.resnet18(weights='IMAGENET1K_V1')
        model.fc = nn.Linear(model.fc.in_features, 10)
        target_layer, in_channels = model.layer4, 512
    elif base == 'MobileNetV3':
        model = models.mobilenet_v3_small(weights='IMAGENET1K_V1')
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, 10)
        target_layer, in_channels = model.features[-1], 576
    elif base == 'ShuffleNetV2':
        model = models.shufflenet_v2_x1_0(weights='IMAGENET1K_V1')
        model.fc = nn.Linear(model.fc.in_features, 10)
        target_layer, in_channels = model.conv5, 1024
    else:
        raise ValueError(f"Unsupported base model: {base}")

    if mode == 'None':
        return model

    # 🎯 核心修复 1：将局部变量绑死为模型的正规子模块成员，使其权重能随 model.parameters() 完美更新和保存
    model.ca = ChannelAttention(in_channels).to(DEVICE)
    model.sa = SpatialAttention().to(DEVICE)
    orig_forward = target_layer.forward

    # 动态重构深层特征图的前向传播逻辑 (调用时从 model 属性中读取)
    def custom_forward(x):
        out = orig_forward(x)
        if mode == 'CBAM':
            out = model.ca(out) * out
            out = model.sa(out) * out
        return out

    # 动态篡改指针，实现注意力机制的无缝切入
    if base == 'ResNet18':
        model.layer4.forward = custom_forward
    elif base == 'MobileNetV3':
        model.features[-1].forward = custom_forward
    elif base == 'ShuffleNetV2':
        model.conv5.forward = custom_forward

    return model


# ==========================================
# 📂 4. 升级版 Dataset 引擎 (CLAHE 动态控制)
# ==========================================
class GC10AdvancedDataset(Dataset):
    def __init__(self, img_paths, label_dir, transform=None, use_clahe=True):
        self.img_paths = img_paths
        self.label_dir = label_dir
        self.transform = transform
        self.use_clahe = use_clahe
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
        if self.use_clahe:
            lab = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2LAB)
            l_channel, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            cl = clahe.apply(l_channel)
            cv2_img = cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2RGB)
        else:
            cv2_img = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB)

        image = Image.fromarray(cv2_img)
        if self.transform: image = self.transform(image)
        return image, label


def build_dataset_splits(data_root, seed, val_ratio=0.2):
    all_images = []
    for i in range(1, 11):
        folder_path = os.path.join(data_root, str(i))
        if os.path.isdir(folder_path):
            for root, _, files in os.walk(folder_path):
                all_images.extend([os.path.join(root, f) for f in files if f.lower().endswith(('.jpg', '.png'))])
    random.seed(seed)
    random.shuffle(all_images)
    split_idx = int(len(all_images) * (1 - val_ratio))
    return all_images[:split_idx], all_images[split_idx:]


# ==========================================
# 🌌 5. 单个宇宙（种子）全套进化沙盒
# ==========================================
def run_universe(seed):
    # 彻底锁死当前宇宙的随机特征
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    print(f"\n🌍 进入宇宙 - 随机种子: {seed} --------------------")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    train_paths, val_paths = build_dataset_splits(DATA_ROOT, seed, val_ratio=0.2)

    alpha_tensor = None
    if LOSS_TYPE == 'Focal':
        train_labels = []
        temp_dataset = GC10AdvancedDataset(train_paths, LABEL_DIR, transform=None, use_clahe=False)
        for _, lbl in temp_dataset: train_labels.append(lbl)
        class_counts = np.bincount(train_labels, minlength=10)
        alpha_weights = 1.0 / (class_counts + 1e-5)
        alpha_weights = alpha_weights / np.sum(alpha_weights) * 10.0
        alpha_tensor = torch.FloatTensor(alpha_weights).to(DEVICE)

    # 4线程异步并行，锁页内存，进程常驻
    train_loader = DataLoader(
        GC10AdvancedDataset(train_paths, LABEL_DIR, transform, use_clahe=USE_CLAHE),
        batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True, persistent_workers=True
    )
    val_loader = DataLoader(
        GC10AdvancedDataset(val_paths, LABEL_DIR, transform, use_clahe=USE_CLAHE),
        batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True, persistent_workers=True
    )

    model = get_model(MODE, BASE_MODEL).to(DEVICE)

    if LOSS_TYPE == 'Focal':
        criterion = MultiClassFocalLoss(alpha=alpha_tensor, gamma=2.0)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    history = []
    best_loss, best_acc, best_p, best_r, best_f1 = 0.0, 0.0, 0.0, 0.0, 0.0

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(inputs), labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * inputs.size(0)

        scheduler.step()
        epoch_loss = running_loss / len(train_paths)

        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                _, preds = torch.max(model(inputs), 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        acc = np.mean(np.array(all_preds) == np.array(all_labels)) * 100
        p, r, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='macro', zero_division=0)

        # 自动记账
        history.append([epoch + 1, epoch_loss, acc, p * 100, r * 100, f1 * 100])

        if (epoch + 1) % 10 == 0:
            print(f"   ➔ 进度: Epoch [{epoch + 1:02d}/{EPOCHS}] 完成... 当前 F1: {f1 * 100:.2f}%")

        if f1 > best_f1:
            best_loss, best_acc, best_p, best_r, best_f1 = epoch_loss, acc, p, r, f1

    print(f"   💾 宇宙 {seed} 完结 | 最佳 F1: {best_f1 * 100:.2f}%")

    # 当前种子跑完立刻生成专属指纹 CSV 账本
    clahe_str = "CLAHE" if USE_CLAHE else "NoCLAHE"
    loss_str = "Focal" if LOSS_TYPE == 'Focal' else "CE"
    df_log = pd.DataFrame(history, columns=['Epoch', 'Train_Loss', 'Val_Acc', 'Precision', 'Recall', 'F1_Score'])
    df_log.to_csv(f'log_robust_{BASE_MODEL}_{MODE}_{clahe_str}_{loss_str}_seed_{seed}.csv', index=False)

    return best_loss, best_acc, best_p * 100, best_r * 100, best_f1 * 100


# ==========================================
# ⚙️ 6. 多种子大一统主控拉练台
# ==========================================
if __name__ == '__main__':
    clahe_str = "CLAHE" if USE_CLAHE else "NoCLAHE"
    loss_str = "Focal" if LOSS_TYPE == 'Focal' else "CE"
    print(f"🛰️ 多种子学术拉练大统一引擎启动 | 骨架: {BASE_MODEL} | 机制: {MODE} | 增强: {clahe_str} | 损失: {loss_str}")
    print(f"📦 跨宇宙打靶计划启动，目标随机种子列表: {SEEDS}")

    start_time = time.time()
    results = []

    for s in SEEDS:
        res = run_universe(s)
        results.append(res)

    print("\n" + "=" * 50)
    print("📊 跨宇宙收官大彩蛋：小论文专属【Mean ± Std】标准学术大表")
    print("=" * 50)
    print(f"实验配置: {BASE_MODEL} + {MODE} ({clahe_str} + {loss_str})")
    print(f"总计耗时: {(time.time() - start_time) / 60:.1f} 分钟")
    print("-" * 50)
    print(f"Loss:      {np.mean([r[0] for r in results]):.4f} ± {np.std([r[0] for r in results]):.4f}")
    print(f"Accuracy:  {np.mean([r[1] for r in results]):.2f}% ± {np.std([r[1] for r in results]):.2f}%")
    print(f"Precision: {np.mean([r[2] for r in results]):.2f}% ± {np.std([r[2] for r in results]):.2f}%")
    print(f"Recall:    {np.mean([r[3] for r in results]):.2f}% ± {np.std([r[3] for r in results]):.2f}%")
    print(
        f"F1-Score:  **{np.mean([r[4] for r in results]):.2f}% ± {np.std([r[4] for r in results]):.2f}%** <-- 🎯 直接复制进论文表格！")
    print("=" * 50)