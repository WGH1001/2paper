# -*- coding = utf-8 -*-
# Author: 魏光辉
# File : get_efficiency_stats.py
# Description: 动态结构分析器 —— 无需任何权重文件，一键测定Params/FLOPs/FPS

import torch
import torch.nn as nn
import time
from torchvision import models
from thop import profile

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==========================================
# 🧠 复刻你的注意力机制拓扑结构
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


def get_empty_model(base, mode):
    """动态纽出空壳网络结构，不需要预训练，纯数算力开销"""
    if base == 'ResNet18':
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 10)
        target_layer, in_channels = model.layer4, 512
    elif base == 'MobileNetV3':
        model = models.mobilenet_v3_small(weights=None)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, 10)
        target_layer, in_channels = model.features[-1], 576
    elif base == 'ShuffleNetV2':
        model = models.shufflenet_v2_x1_0(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 10)
        target_layer, in_channels = model.conv5, 1024

    if mode == 'None':
        return model

    model.ca = ChannelAttention(in_channels).to(DEVICE)
    model.sa = SpatialAttention().to(DEVICE)
    orig_forward = target_layer.forward

    def custom_forward(x):
        out = orig_forward(x)
        out = model.ca(out) * out
        out = model.sa(out) * out
        return out

    if base == 'ResNet18':
        model.layer4.forward = custom_forward
    elif base == 'MobileNetV3':
        model.features[-1].forward = custom_forward
    elif base == 'ShuffleNetV2':
        model.conv5.forward = custom_forward

    return model


# ==========================================
# 🛰️ 测试主控台
# ==========================================
if __name__ == '__main__':
    backbones = ['ResNet18', 'MobileNetV3', 'ShuffleNetV2']
    modes = ['None', 'CBAM']

    # 模拟标准的工业单张输入张量 (Batch=1, 3通道, 224x224)
    dummy_input = torch.randn(1, 3, 224, 224).to(DEVICE)

    print(f"⚙️ 正在当前设备 [{DEVICE}] 上执行架构效率点盘...")
    print("-" * 75)
    print(f"{'Backbone':<15} | {'Mode':<6} | {'Params (M)':<10} | {'FLOPs (G)':<10} | {'FPS':<10}")
    print("-" * 75)

    for base in backbones:
        for mode in modes:
            # 1. 瞬间抓出一个全新的结构空壳
            model = get_empty_model(base, mode).to(DEVICE)
            model.eval()

            # 2. 用 thop 统计参数量与计算量
            with torch.no_grad():
                macs, params = profile(model, inputs=(dummy_input,), verbose=False)

            # 3. 测定纯粹的前向传播吞吐量 (FPS)
            # 先热身 10 次，排除硬件首次加载的偶发延迟
            with torch.no_grad():
                for _ in range(10): _ = model(dummy_input)

                # 正式计时循环 100 次跑图
                start_time = time.time()
                for _ in range(100):
                    _ = model(dummy_input)
                end_time = time.time()

            total_time = end_time - start_time
            fps = 100 / total_time

            # 转换格式：macs即FLOPs，除以1e9换算成G；params除以1e6换算成M
            print(f"{base:<15} | {mode:<6} | {params / 1e6:<10.3f} | {macs / 1e9:<10.3f} | {fps:<10.1f}")

    print("-" * 75)
    print("🎉 盘点完毕！数据已经洗好，直接摘抄进论文对应的复杂度表格即可！")