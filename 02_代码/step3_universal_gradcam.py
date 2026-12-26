# -*- coding = utf-8 -*-
# File : step6_universal_gradcam.py
# Description: 万能 Grad-CAM 热力图生成器 (属性挂载注册与串行数学逻辑完美修复版)

import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from torchvision import transforms, models
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
import torch.nn as nn
import os

# ==========================================
# 🛠️ 控制台：你需要生成哪张图？
# ==========================================
PLOT_TARGET = 2  # 填 1 (跑图2: NEU) 或 2 (跑图4: GC10)

if PLOT_TARGET == 1:
    NUM_CLASSES = 6
    # 本地 NEU-DET 测试图片路径 (请根据你本地实际存在的图片修改)
    TEST_IMAGE = 'NEU-DET/validation/images/scratches/scratches_292.jpg'
    WEIGHT_NONE = 'weights_best_ResNet18_None.pth'
    WEIGHT_CBAM = 'weights_best_ResNet18_CBAM.pth'
    SAVE_NAME = 'Fig2_NEU_GradCAM_Compare.png'
    TITLE_STR = "NEU-DET (patches)"

elif PLOT_TARGET == 2:
    NUM_CLASSES = 10
    # 本地 GC10-DET 测试图片路径 (🎯 已同步更换为第9类折痕文件夹下的真实图片样本名)
    TEST_IMAGE = 'GC10-DET/8/img_03_4402724500_01242.jpg'
    WEIGHT_NONE = 'weights_best_GC10_ResNet18_None_NoCLAHE_CE_Pretrained.pth'
    WEIGHT_CBAM = 'weights_best_GC10_ResNet18_CBAM_NoCLAHE_CE_Pretrained.pth'
    SAVE_NAME = 'Fig4_GC10_GradCAM_Compare.png'
    TITLE_STR = "GC10-DET (Pretrained)"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==========================================
# 🧠 模型结构定义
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


def get_cam_image(weight_path, mode, img_tensor, rgb_img):
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)

    if mode == 'CBAM':
        # 🎯 核心修复 1：必须作为 model 的正规子模块挂载，确保 load_state_dict 时对应的 key 能完全匹配
        model.ca = ChannelAttention(512).to(DEVICE)
        model.sa = SpatialAttention().to(DEVICE)
        orig_forward = model.layer4.forward

        # 动态重构串行前向传播 (调用时从 model 属性中读取)
        def custom_forward(x):
            out = orig_forward(x)
            out = model.ca(out) * out
            out = model.sa(out) * out
            return out

        model.layer4.forward = custom_forward

    try:
        # 🎯 核心修复 2：此时加载真正包含 CBAM 成员的新权重文件，即可 100% 完美对齐
        model.load_state_dict(torch.load(weight_path, map_location=DEVICE, weights_only=True))
    except Exception as e:
        print(f"❌ 加载权重 {weight_path} 失败: {e}")
        return np.zeros_like(rgb_img)

    model.to(DEVICE).eval()
    cam = GradCAM(model=model, target_layers=[model.layer4[-1]])
    grayscale_cam = cam(input_tensor=img_tensor, targets=None)[0, :]
    return show_cam_on_image(np.float32(rgb_img) / 255, grayscale_cam, use_rgb=True)


# ==========================================
# 🖼️ 开始执行双图并排对比
# ==========================================
if __name__ == '__main__':
    if not os.path.exists(TEST_IMAGE):
        print(f"❌ 找不到图片: {TEST_IMAGE} \n👉 请检查代码开头的 TEST_IMAGE 路径或图片文件名是否正确！")
        exit()

    print(f"🚀 启动并排对比生成器 -> 目标图片: {TEST_IMAGE}")

    # 图像预处理
    bgr_img = cv2.imread(TEST_IMAGE)
    rgb_img = cv2.resize(cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB), (224, 224))
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    input_tensor = transform(rgb_img).unsqueeze(0).to(DEVICE)

    print("   ➔ 正在生成 Baseline 热力图...")
    cam_none = get_cam_image(WEIGHT_NONE, 'None', input_tensor, rgb_img)

    print("   ➔ 正在生成 CBAM 热力图...")
    cam_cbam = get_cam_image(WEIGHT_CBAM, 'CBAM', input_tensor, rgb_img)

    # 绘图艺术排版 (1行3列：原图, Baseline, CBAM)
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.title(f"Original Image", fontsize=14, fontweight='bold')
    plt.imshow(rgb_img);
    plt.axis('off')

    plt.subplot(1, 3, 2)
    plt.title(f"Baseline (None)", fontsize=14, fontweight='bold')
    plt.imshow(cam_none);
    plt.axis('off')

    plt.subplot(1, 3, 3)
    plt.title(f"+ CBAM Attention", fontsize=14, fontweight='bold', color='red')
    plt.imshow(cam_cbam);
    plt.axis('off')

    plt.suptitle(TITLE_STR, fontsize=16, fontweight='bold', y=1.05)
    plt.tight_layout()
    plt.savefig(SAVE_NAME, dpi=300, bbox_inches='tight')
    print(f"🎉 并排对比图已保存为: {SAVE_NAME}")
    plt.show()