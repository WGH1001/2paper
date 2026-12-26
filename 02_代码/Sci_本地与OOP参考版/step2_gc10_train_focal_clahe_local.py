# -*- coding = utf-8 -*-
# Time : 2026/5/25
# Author: 魏光辉
# File : step2_gc10_train_focal_clahe.py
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
# 🛠️ 1. 核心期刊高阶配置区：上帝控制台 (随时切换消融变量)
# ==========================================
BASE_MODEL = 'ResNet18'

# 🎛️ 变量一：注意力机制
MODE = 'None'  # 可选: 'None', 'Spatial', 'Channel', 'CBAM'
# 🎛️ 变量二：在线对比度增强开关
USE_CLAHE = False  # 可选: True (开启), False (关闭)
# 🎛️ 变量三：损失函数开关
LOSS_TYPE = 'CE'  # 可选: 'Focal' (对抗不平衡), 'CE' (标准交叉熵)
# 🎛️ 变量四：是否开启 ImageNet 预训练底座
PRETRAINED = True  # 🎯 跑种子和正常实验留 True；回头补从零训练的消融实验时改写为 False

EPOCHS = 50
BATCH_SIZE = 16
LEARNING_RATE = 0.001
SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 🎯 核心修改：让系统根据 USE_CLAHE 开关，自动在底层挑选不同的文件夹
#如果预处理clahe，就去224行改成False
DATA_DIR_NAME = 'GC10-DET-CLAHE' if USE_CLAHE else 'GC10-DET'
DATA_ROOT = f'{DATA_DIR_NAME}'  #/home/featurize/work/paper/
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
# 🧠 3. 创新注意力机制拓扑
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


def get_model(mode='None', base='ResNet18', pretrained=True):
    """
    自适应模型加载厂：完美挂载真正可训练与保存的 CBAM 模块
    """
    # 🎯 根据传参动态锁死权重类型
    weight_preset = 'IMAGENET1K_V1' if pretrained else None
    model = models.resnet18(weights=weight_preset)

    model.fc = nn.Linear(model.fc.in_features, 10)
    if mode == 'None':
        return model

    # 🎯 核心修复 1：必须挂载为 model 的属性，注册成正规子模块，使其能正常训练、保存权重
    model.ca = ChannelAttention(512).to(DEVICE)
    model.sa = SpatialAttention().to(DEVICE)
    orig_forward = model.layer4.forward

    # 动态重构深层特征图的前向传播逻辑 (调用时从 model 属性中读取)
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


def build_dataset_splits(data_root, val_ratio=0.2):
    all_images = []
    for i in range(1, 11):
        folder_path = os.path.join(data_root, str(i))
        if os.path.isdir(folder_path):
            for root, _, files in os.walk(folder_path):
                all_images.extend([os.path.join(root, f) for f in files if f.lower().endswith(('.jpg', '.png'))])
    random.seed(SEED)
    random.shuffle(all_images)
    split_idx = int(len(all_images) * (1 - val_ratio))
    return all_images[:split_idx], all_images[split_idx:]


# ==========================================
# ⚙️ 5. 主流水线
# ==========================================
if __name__ == '__main__':
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    print(f"🛰️ 策略组合启动 | 网络: {BASE_MODEL} | 机制: {MODE} | CLAHE: {USE_CLAHE} | Loss: {LOSS_TYPE}")
    train_paths, val_paths = build_dataset_splits(DATA_ROOT, val_ratio=0.2)

    alpha_tensor = None
    if LOSS_TYPE == 'Focal':
        train_labels = []
        temp_dataset = GC10AdvancedDataset(train_paths, LABEL_DIR, transform=None, use_clahe=False)
        for _, lbl in temp_dataset: train_labels.append(lbl)
        class_counts = np.bincount(train_labels, minlength=10)
        alpha_weights = 1.0 / (class_counts + 1e-5)
        alpha_weights = alpha_weights / np.sum(alpha_weights) * 10.0
        alpha_tensor = torch.FloatTensor(alpha_weights).to(DEVICE)
        print("   ✅ 自适应 Focal 权重加载完毕，锁定小样本！")

    # ❌ 原本写的是 use_clahe=USE_CLAHE
    # ✅ 手动改成：写死为 False，全权交给外层文件夹，彻底释放 CPU 算力瓶颈！
    train_loader = DataLoader(
        GC10AdvancedDataset(train_paths, LABEL_DIR, transform, use_clahe=False),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,  # 充分压榨多核性能
        pin_memory=True,
        persistent_workers=True  # 工人常驻，避免重新创建进程
    )

    val_loader = DataLoader(
        GC10AdvancedDataset(val_paths, LABEL_DIR, transform, use_clahe=False),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True
    )

    model = get_model(MODE, BASE_MODEL, PRETRAINED).to(DEVICE)

    if LOSS_TYPE == 'Focal':
        criterion = MultiClassFocalLoss(alpha=alpha_tensor, gamma=2.0)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    history = []
    best_f1 = 0.0

    clahe_str = "CLAHE" if USE_CLAHE else "NoCLAHE"
    loss_str = "Focal" if LOSS_TYPE == 'Focal' else "CE"

    # 🎯 将下划线写在里面：如果是预训练就是 _Pretrained，如果不是就是空，完美对齐历史命名！
    pretrained_str = "_Pretrained" if PRETRAINED else ""
    run_signature = f"{BASE_MODEL}_{MODE}_{clahe_str}_{loss_str}{pretrained_str}"

    for epoch in range(EPOCHS):
        start_time = time.time()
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
        precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average='macro',
                                                                   zero_division=0)

        epoch_time = time.time() - start_time
        print(
            f"Epoch [{epoch + 1:02d}/{EPOCHS}] | 耗时: {epoch_time:.1f}s | Loss: {epoch_loss:.4f} | Acc: {acc:.2f}% | P: {precision * 100:.2f}% | R: {recall * 100:.2f}% | F1: {f1 * 100:.2f}%")
        history.append([epoch + 1, epoch_loss, acc, precision * 100, recall * 100, f1 * 100])

        if f1 > best_f1:
            best_f1 = f1
            weight_name = f'weights_best_GC10_{run_signature}.pth'
            torch.save(model.state_dict(), weight_name)

    df_log = pd.DataFrame(history, columns=['Epoch', 'Train_Loss', 'Val_Acc', 'Precision', 'Recall', 'F1_Score'])
    df_log.to_csv(f'log_GC10_{run_signature}.csv', index=False)
    print(f"\n🎉 运行完毕！日志保存为: log_GC10_{run_signature}.csv")