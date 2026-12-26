# -*- coding: utf-8 -*-
# Time : 2026/6/5
# Author: 魏光辉
# File : step2_gc10_robust_final_clean.py
# Description: GC10 多种子究极体（全解耦数据洗牌 + OOP封装 + 带数字高颜热力图 + Enum权重）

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

# 强制使用无头模式画图，防 Linux 服务器断连报错
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from PIL import Image
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix
from sklearn.model_selection import train_test_split

# ==========================================
# 1. 配置区
# ==========================================
BASE_MODEL = 'ShuffleNetV2'  # 可选: ResNet18 / MobileNetV3 / ShuffleNetV2
MODE = 'CBAM'  # 可选: None / Spatial / Channel / CBAM
USE_CLAHE = False  # True -> 用预处理后的 CLAHE 数据集；False -> 原始数据集
LOSS_TYPE = 'CE'  # 可选: CE / Focal
PRETRAINED = True

EPOCHS = 50
BATCH_SIZE = 16
LEARNING_RATE = 1e-3
SEEDS = [42, 3407, 2026]
NUM_WORKERS = 4
NUM_CLASSES = 10

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
DATA_DIR_NAME = 'GC10-DET-CLAHE' if USE_CLAHE else 'GC10-DET'
DATA_ROOT = f'/home/featurize/work/paper/{DATA_DIR_NAME}'
LABEL_DIR = os.path.join(DATA_ROOT, 'label')
DATA_TAG = 'CLAHE' if USE_CLAHE else 'NoCLAHE'


# ==========================================
# 2. 随机性控制与高颜值画图
# ==========================================
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def save_confusion_matrix_heatmap(cm: np.ndarray, path: str, title: str) -> None:
    """保存带数字标注的高级蓝色渐变混淆矩阵热力图"""
    plt.figure(figsize=(8, 7))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(title)
    plt.colorbar()
    ticks = np.arange(NUM_CLASSES)
    plt.xticks(ticks, ticks)
    plt.yticks(ticks, ticks)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')

    # 智能标注数字：如果过暗则用白字，过亮则用黑字
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            text = f"{val:.1f}" if isinstance(val, (float, np.floating)) else str(int(val))
            plt.text(j, i, text,
                     ha="center", va="center",
                     color="white" if val > thresh else "black")

    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()


# ==========================================
# 3. Loss
# ==========================================
class MultiClassFocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        self.alpha = alpha

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        if self.alpha is not None:
            alpha = self.alpha.to(inputs.device)
            focal_loss = alpha[targets] * focal_loss
        if self.reduction == 'mean':
            return focal_loss.mean()
        if self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


# ==========================================
# 4. Attention
# ==========================================
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super().__init__()
        hidden = max(in_planes // ratio, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_planes, hidden, 1, bias=False)
        self.relu1 = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(hidden, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        return self.sigmoid(avg_out + max_out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        return self.sigmoid(self.conv1(x))


# ==========================================
# 5. OOP 标准 Backbone Wrappers (采用更稳健的 Enum 权重加载)
# ==========================================
class ResNet18WithAttention(nn.Module):
    def __init__(self, mode='None', pretrained=True):
        super().__init__()
        try:
            weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        except Exception:
            weights = None
        backbone = models.resnet18(weights=weights)
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.avgpool = backbone.avgpool
        self.fc = nn.Linear(backbone.fc.in_features, NUM_CLASSES)
        self.mode = mode
        self.ca = ChannelAttention(512).to(DEVICE) if mode in ('Channel', 'CBAM') else None
        self.sa = SpatialAttention().to(DEVICE) if mode in ('Spatial', 'CBAM') else None

    def _apply_attention(self, x):
        if self.mode == 'Channel' and self.ca is not None:
            x = self.ca(x) * x
        elif self.mode == 'Spatial' and self.sa is not None:
            x = self.sa(x) * x
        elif self.mode == 'CBAM' and self.ca is not None and self.sa is not None:
            x = self.ca(x) * x
            x = self.sa(x) * x
        return x

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self._apply_attention(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


class MobileNetV3SmallWithAttention(nn.Module):
    def __init__(self, mode='None', pretrained=True):
        super().__init__()
        try:
            weights = models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        except Exception:
            weights = None
        backbone = models.mobilenet_v3_small(weights=weights)
        backbone.classifier[3] = nn.Linear(backbone.classifier[3].in_features, NUM_CLASSES)
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.classifier = backbone.classifier
        self.mode = mode
        self.ca = ChannelAttention(576).to(DEVICE) if mode in ('Channel', 'CBAM') else None
        self.sa = SpatialAttention().to(DEVICE) if mode in ('Spatial', 'CBAM') else None

    def _apply_attention(self, x):
        if self.mode == 'Channel' and self.ca is not None:
            x = self.ca(x) * x
        elif self.mode == 'Spatial' and self.sa is not None:
            x = self.sa(x) * x
        elif self.mode == 'CBAM' and self.ca is not None and self.sa is not None:
            x = self.ca(x) * x
            x = self.sa(x) * x
        return x

    def forward(self, x):
        x = self.features(x)
        x = self._apply_attention(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


class ShuffleNetV2WithAttention(nn.Module):
    def __init__(self, mode='None', pretrained=True):
        super().__init__()
        try:
            weights = models.ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1 if pretrained else None
        except Exception:
            weights = None
        backbone = models.shufflenet_v2_x1_0(weights=weights)
        backbone.fc = nn.Linear(backbone.fc.in_features, NUM_CLASSES)
        self.conv1 = backbone.conv1
        self.maxpool = backbone.maxpool
        self.stage2 = backbone.stage2
        self.stage3 = backbone.stage3
        self.stage4 = backbone.stage4
        self.conv5 = backbone.conv5
        self.fc = backbone.fc
        self.mode = mode
        self.ca = ChannelAttention(1024).to(DEVICE) if mode in ('Channel', 'CBAM') else None
        self.sa = SpatialAttention().to(DEVICE) if mode in ('Spatial', 'CBAM') else None

    def _apply_attention(self, x):
        if self.mode == 'Channel' and self.ca is not None:
            x = self.ca(x) * x
        elif self.mode == 'Spatial' and self.sa is not None:
            x = self.sa(x) * x
        elif self.mode == 'CBAM' and self.ca is not None and self.sa is not None:
            x = self.ca(x) * x
            x = self.sa(x) * x
        return x

    def forward(self, x):
        x = self.conv1(x)
        x = self.maxpool(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.conv5(x)
        x = self._apply_attention(x)
        x = x.mean([2, 3])
        x = self.fc(x)
        return x


def get_model(mode='None', base='ResNet18', pretrained=True):
    if base == 'ResNet18':
        return ResNet18WithAttention(mode=mode, pretrained=pretrained)
    if base == 'MobileNetV3':
        return MobileNetV3SmallWithAttention(mode=mode, pretrained=pretrained)
    if base == 'ShuffleNetV2':
        return ShuffleNetV2WithAttention(mode=mode, pretrained=pretrained)
    raise ValueError(f'Unsupported Base Model: {base}')


# ==========================================
# 6. Dataset 引擎与解耦解析器
# ==========================================
class GC10AdvancedDataset(Dataset):
    def __init__(self, img_paths, labels, transform=None, use_clahe=False):
        self.img_paths = img_paths
        self.labels = labels
        self.transform = transform
        self.use_clahe = use_clahe

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        label = self.labels[idx]

        cv2_img = cv2.imread(img_path)
        if cv2_img is None:
            raise ValueError(f'读取图片失败或图像损坏: {img_path}')

        if self.use_clahe:
            lab = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2LAB)
            l_channel, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            cl = clahe.apply(l_channel)
            cv2_img = cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2RGB)
        else:
            cv2_img = cv2.cvtColor(cv2_img, cv2.COLOR_BGR2RGB)

        image = Image.fromarray(cv2_img)
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def scan_and_parse_dataset_once(data_root, label_dir):
    """
    🎯 新增：全量扫描解析，避免多 Seed 重复读硬盘，提速百倍
    """
    all_images, all_labels = [], []
    name_to_idx = {
        'punching_hole': 0, 'welding_line': 1, 'crescent_gap': 2,
        'water_spot': 3, 'oil_spot': 4, 'silk_spot': 5,
        'inclusion': 6, 'rolled_pit': 7, 'crease': 8, 'waist_folding': 9,
    }

    print(f'正在扫描并一次性加载 {data_root} 元数据...')
    for i in range(1, 11):
        folder_path = os.path.join(data_root, str(i))
        if not os.path.isdir(folder_path): continue

        for root, _, files in os.walk(folder_path):
            for f in files:
                if not f.lower().endswith(('.jpg', '.png')): continue
                img_path = os.path.join(root, f)
                base_name = os.path.splitext(f)[0]
                xml_path = os.path.join(label_dir, base_name + '.xml')

                label = i - 1
                if os.path.exists(xml_path):
                    try:
                        tree = ET.parse(xml_path)
                        obj = tree.getroot().find('object')
                        if obj is not None:
                            name_node = obj.find('name')
                            if name_node is not None and name_node.text:
                                obj_name = name_node.text.strip().lower().replace(' ', '_')
                                if obj_name in name_to_idx:
                                    label = name_to_idx[obj_name]
                    except Exception as e:
                        pass  # 容错处理

                all_images.append(img_path)
                all_labels.append(label)

    if len(all_images) == 0:
        raise RuntimeError(f'未在 {data_root} 中找到可用图片')
    return all_images, all_labels


# ==========================================
# 7. 单宇宙引擎 (包含 Focal Loss 动态算子)
# ==========================================
def run_universe(seed, all_images, all_labels, run_signature):
    # 🎯 最严苛的鲁棒性测试：每次 Seed，不仅重置网络，还独立重新打散数据集！
    set_seed(seed)

    train_paths, val_paths, train_labels, val_labels = train_test_split(
        all_images,
        all_labels,
        test_size=0.2,
        stratify=all_labels,
        random_state=seed,  # 🎯 核心改变：数据洗牌跟随 Seed 走！
    )

    alpha_tensor = None
    if LOSS_TYPE == 'Focal':
        # 🎯 由于数据重新切分了，每一轮的 Focal 权重都要重新动态计算
        class_counts = np.bincount(train_labels, minlength=NUM_CLASSES)
        alpha_weights = 1.0 / (class_counts + 1e-5)
        alpha_weights = alpha_weights / np.sum(alpha_weights) * NUM_CLASSES
        alpha_tensor = torch.FloatTensor(alpha_weights).to(DEVICE)
        print(f'✅ 宇宙 {seed}: 自适应 Focal 权重已重新加载')

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        GC10AdvancedDataset(train_paths, train_labels, transform=transform, use_clahe=False),
        batch_size=BATCH_SIZE, shuffle=True, generator=g, worker_init_fn=seed_worker,
        num_workers=NUM_WORKERS, pin_memory=True, persistent_workers=(NUM_WORKERS > 0),
    )

    val_loader = DataLoader(
        GC10AdvancedDataset(val_paths, val_labels, transform=transform, use_clahe=False),
        batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS,
        pin_memory=True, persistent_workers=(NUM_WORKERS > 0),
    )

    model = get_model(MODE, BASE_MODEL, PRETRAINED).to(DEVICE)

    if LOSS_TYPE == 'Focal':
        criterion = MultiClassFocalLoss(alpha=alpha_tensor, gamma=2.0)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    history = []
    # 🎯 修复 Bug：初始 F1 必须为 -1.0，防止死锁
    best_loss, best_acc, best_p, best_r, best_f1 = 0.0, 0.0, 0.0, 0.0, -1.0
    best_cm = None

    weight_name = f'weights_{run_signature}_seed_{seed}.pth'
    csv_name = f'log_{run_signature}_seed_{seed}.csv'
    cm_name = f'cm_{run_signature}_seed_{seed}.csv'
    heatmap_name = f'heatmap_{run_signature}_seed_{seed}.png'

    for epoch in range(1, EPOCHS + 1):
        start_time = time.time()
        model.train()
        running_loss = 0.0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * inputs.size(0)

        scheduler.step()
        epoch_loss = running_loss / len(train_paths)

        model.eval()
        all_preds, all_labels_val = [], []
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(DEVICE, non_blocking=True), labels.to(DEVICE, non_blocking=True)
                outputs = model(inputs)
                preds = torch.argmax(outputs, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels_val.extend(labels.cpu().numpy())

        acc = (np.array(all_preds) == np.array(all_labels_val)).mean() * 100.0
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels_val, all_preds, average='macro', zero_division=0
        )

        current_lr = scheduler.get_last_lr()[0]
        epoch_time = time.time() - start_time

        print(
            f'Seed [{seed}] Epoch [{epoch:02d}/{EPOCHS}] | LR: {current_lr:.6f} | '
            f'耗时: {epoch_time:.1f}s | Loss: {epoch_loss:.4f} | Acc: {acc:.2f}% | '
            f'P: {precision * 100:.2f}% | R: {recall * 100:.2f}% | F1: {f1 * 100:.2f}%'
        )

        history.append([epoch, epoch_loss, acc, precision * 100, recall * 100, f1 * 100, current_lr])

        if f1 > best_f1:
            best_loss, best_acc, best_p, best_r, best_f1 = epoch_loss, acc, precision, recall, f1
            best_cm = confusion_matrix(all_labels_val, all_preds, labels=list(range(NUM_CLASSES)))
            torch.save(model.state_dict(), weight_name)

    df_log = pd.DataFrame(history, columns=['Epoch', 'Train_Loss', 'Val_Acc', 'Precision', 'Recall', 'F1_Score', 'LR'])
    df_log.to_csv(csv_name, index=False)

    if best_cm is not None:
        pd.DataFrame(best_cm).to_csv(cm_name, index=False)
        save_confusion_matrix_heatmap(best_cm, heatmap_name, title=f'Confusion Matrix | Seed {seed}')

    print(f'   💾 宇宙 {seed} 完结 | 最佳 F1: {best_f1 * 100:.2f}% | 权重: {weight_name}')

    return best_loss, best_acc, best_p * 100, best_r * 100, best_f1 * 100, best_cm


# ==========================================
# 8. 主控拉练台
# ==========================================
if __name__ == '__main__':
    print(f'🛰️ 多种子学术拉练大统一引擎启动 | 骨架: {BASE_MODEL}')
    print(f'策略组合: 网络={BASE_MODEL} | 机制={MODE} | 数据={DATA_TAG} | Loss={LOSS_TYPE} | Pretrained={PRETRAINED}')

    # 1. 一次性解析全部图片和标签（极大提速！）
    all_images_list, all_labels_list = scan_and_parse_dataset_once(DATA_ROOT, LABEL_DIR)

    clahe_str = 'CLAHE' if USE_CLAHE else 'NoCLAHE'
    loss_str = 'Focal' if LOSS_TYPE == 'Focal' else 'CE'
    pretrained_str = '_Pretrained' if PRETRAINED else ''
    run_signature = f'SCI_Robust_GC10_{BASE_MODEL}_{MODE}_{clahe_str}_{loss_str}{pretrained_str}_bs{BATCH_SIZE}_lr{LEARNING_RATE}'

    results = []
    all_cms = []
    start_time = time.time()

    # 2. 正式打靶
    for s in SEEDS:
        print(f"\n{'=' * 40}\n🚀 正在点火宇宙种子: {s}\n{'=' * 40}")
        # 将完整数据集传进去，内部用 seed 重新切分
        res = run_universe(s, all_images_list, all_labels_list, run_signature)
        results.append(res[:5])
        all_cms.append(res[5])

    # 3. 计算跨宇宙平均混淆矩阵并画图
    if len(all_cms) > 0:
        mean_cm = np.mean(np.stack(all_cms, axis=0), axis=0)
        pd.DataFrame(mean_cm).to_csv(f'cm_mean_{run_signature}.csv', index=False)
        save_confusion_matrix_heatmap(mean_cm, f'heatmap_mean_{run_signature}.png',
                                      title='Mean Confusion Matrix Across Seeds')

    print('\n' + '=' * 50)
    print('📊 小论文专属【Mean ± Std】标准学术大表 (数据完全独立划分)')
    print('=' * 50)
    print(f'总计耗时: {(time.time() - start_time) / 60:.1f} 分钟')
    print('-' * 50)
    print(f'Loss:      {np.mean([r[0] for r in results]):.4f} ± {np.std([r[0] for r in results]):.4f}')
    print(f'Accuracy:  {np.mean([r[1] for r in results]):.2f}% ± {np.std([r[1] for r in results]):.2f}%')
    print(f'Precision: {np.mean([r[2] for r in results]):.2f}% ± {np.std([r[2] for r in results]):.2f}%')
    print(f'Recall:    {np.mean([r[3] for r in results]):.2f}% ± {np.std([r[3] for r in results]):.2f}%')
    print(f'F1-Score:  **{np.mean([r[4] for r in results]):.2f}% ± {np.std([r[4] for r in results]):.2f}%**')
    print('=' * 50)