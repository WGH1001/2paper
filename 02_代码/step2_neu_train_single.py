# -*- coding = utf-8 -*-
# Time : 2026/5/22 23:54
# Author: 魏光辉
# File : step2_neu_train_single.py
# Software: PyCharm

import os
import time
import random
import xml.etree.ElementTree as ET
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import precision_recall_fscore_support

# ==========================================
# 🛠️ 1. 核心期刊配置区：实验控制台
# ==========================================
MODE = 'Channel'  # 必跑消融选项: 'None', 'Spatial', 'Channel', 'CBAM'
BASE_MODEL = 'ResNet18'  # 主干网络可选: 'ResNet18', 'MobileNetV3', 'ShuffleNetV2'

EPOCHS = 50
BATCH_SIZE = 16
LEARNING_RATE = 0.001
SEED = 42  # 固定单次拉练的基准随机种子

# 自动检测硬件算力
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==========================================
# 🧠 2. 核心创新模块：空间与通道双重注意力机制 (CBAM)
# ==========================================
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)

        # 共享多层感知机 (MLP)
        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu1(self.fc1(self.avg_pool(x))))
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        assert kernel_size in (3, 7), 'kernel size must be 3 or 7'
        padding = 3 if kernel_size == 7 else 1
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        out = torch.cat([avg_out, max_out], dim=1)
        out = self.conv1(out)
        return self.sigmoid(out)


# ==========================================
# 🏗️ 3. 动态拓扑网络加工厂 (即插即用接口)
# ==========================================
def get_model(mode='None', base='ResNet18'):
    """
    根据控制台参数，动态构建主干网络并完成深层注意力特征正规挂载
    """
    if base == 'ResNet18':
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 6)  # 东北大学标准 6 分类
        target_layer = model.layer4
        in_channels = 512

    elif base == 'MobileNetV3':
        model = models.mobilenet_v3_small(weights=None)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, 6)
        target_layer = model.features[-1]
        in_channels = 576

    elif base == 'ShuffleNetV2':
        model = models.shufflenet_v2_x1_0(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 6)
        target_layer = model.conv5
        in_channels = 1024

    if mode == 'None':
        return model

    # 🎯 核心修复：必须显式注册为 model 的成员属性，否则 PyTorch 引擎无法识别并训练其权重
    model.ca = ChannelAttention(in_channels).to(DEVICE)
    model.sa = SpatialAttention().to(DEVICE)
    orig_forward = target_layer.forward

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

    # 动态绑定前向传播指针，实现注意力机制的无缝切入
    if base == 'ResNet18':
        model.layer4.forward = custom_forward
    elif base == 'MobileNetV3':
        model.features[-1].forward = custom_forward
    elif base == 'ShuffleNetV2':
        model.conv5.forward = custom_forward

    return model


# ==========================================
# 📂 4. 工业级 XML 自动化解析 Dataset 引擎 (终极防弹版)
# ==========================================
class NEUDatasetForCls(Dataset):
    def __init__(self, img_dir, anno_dir, transform=None):
        self.img_dir = img_dir
        self.anno_dir = anno_dir
        self.transform = transform
        self.img_paths = []

        # 兼容子文件夹嵌套，递归寻找所有图片
        for root, dirs, files in os.walk(img_dir):
            for file in files:
                if file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    self.img_paths.append(os.path.join(root, file))

        self.label_map = {
            'crazing': 0, 'inclusion': 1, 'patches': 2,
            'pitted': 3, 'rolled-in_scale': 4, 'scratches': 5
        }

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        base_name = os.path.splitext(os.path.basename(img_path))[0]

        # 兼容 XML 是平铺的，还是在对应的子文件夹里
        xml_flat = os.path.join(self.anno_dir, base_name + '.xml')
        rel_path = os.path.relpath(os.path.dirname(img_path), self.img_dir)
        xml_sub = os.path.join(self.anno_dir, rel_path, base_name + '.xml')

        xml_path = xml_flat if os.path.exists(xml_flat) else xml_sub

        label = 0
        # 后备方案：如果 XML 找不到了，用它所在的子文件夹名字作为标签
        parent_name = os.path.basename(os.path.dirname(img_path)).lower().replace('-', '_')

        if os.path.exists(xml_path):
            try:
                tree = ET.parse(xml_path)
                obj_name = tree.getroot().find('object').find('name').text.strip().lower().replace(' ', '_')
                if obj_name in self.label_map:
                    label = self.label_map[obj_name]
            except Exception:
                if parent_name in self.label_map: label = self.label_map[parent_name]
        else:
            if parent_name in self.label_map: label = self.label_map[parent_name]

        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label


# ==========================================
# 🔒 5. 完全可复现性锁死机制
# ==========================================
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# ==========================================
# ⚙️ 6. 主流水线拉练控制台
# ==========================================
if __name__ == '__main__':
    # 彻底锁死随机性
    seed_everything(SEED)

    # 规范化学术图像预处理流
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    print("🛰️ 正在载入东北大学 NEU-DET 图像特征流...")
    train_dataset = NEUDatasetForCls(
        img_dir='NEU-DET/train/images',
        anno_dir='NEU-DET/train/annotations',
        transform=transform
    )
    val_dataset = NEUDatasetForCls(
        img_dir='NEU-DET/validation/images',
        anno_dir='NEU-DET/validation/annotations',
        transform=transform
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)

    # 从加工厂提货模型
    model = get_model(MODE, BASE_MODEL).to(DEVICE)

    # 采用标准多分类交叉熵损失
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    print(f"\n🔥 基础拉练点火 | 拓扑网络: {BASE_MODEL} | 机制状态: {MODE} | 设备: {DEVICE.type.upper()}")
    print(f"📦 样本盘点 | 训练集规模: {len(train_dataset)} | 验证集规模: {len(val_dataset)}\n")

    history = []
    best_f1 = 0.0

    for epoch in range(EPOCHS):
        start_time = time.time()

        # --- 训练阶段 ---
        model.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * inputs.size(0)

        scheduler.step()
        epoch_loss = running_loss / len(train_dataset)

        # --- 验证评估阶段 ---
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        # 动态计算整体准确率 Acc
        acc = np.mean(np.array(all_preds) == np.array(all_labels)) * 100

        # 严格执行学术核心期刊多分类 macro (宏平均) 计算规范
        precision, recall, f1, _ = precision_recall_fscore_support(
            all_labels, all_preds, average='macro', zero_division=0)

        epoch_time = time.time() - start_time

        # 格式化输出五大并列核心指标
        print(
            f"Epoch [{epoch + 1:02d}/{EPOCHS}] | 耗时: {epoch_time:.1f}s | Loss: {epoch_loss:.4f} | Acc: {acc:.2f}% | P: {precision * 100:.2f}% | R: {recall * 100:.2f}% | F1: {f1 * 100:.2f}%")

        # 历史数据归档
        history.append([epoch + 1, epoch_loss, acc, precision * 100, recall * 100, f1 * 100])

        # 自动捕获并保存包含真正注意力模块权重的最佳 PTH
        if f1 > best_f1:
            best_f1 = f1
            weight_name = f'weights_best_{BASE_MODEL}_{MODE}.pth'
            torch.save(model.state_dict(), weight_name)
            print(f"   💾 [权重同步] 监测到 F1-Score 突破至 {f1 * 100:.2f}%, 最佳模型已锁死至: {weight_name}")

    # 导出日志
    df_log = pd.DataFrame(history, columns=['Epoch', 'Train_Loss', 'Val_Acc', 'Precision', 'Recall', 'F1_Score'])
    log_filename = f'log_NEU_single_{BASE_MODEL}_{MODE}.csv'
    df_log.to_csv(log_filename, index=False)
    print(f"\n🎉 基础拉练大功告成！全轮次全指标历史账本已安全导出为: {log_filename}")