# -*- coding = utf-8 -*-
# Author: 魏光辉
# File : tools_preload_clahe.py
# Description: 离线生成 CLAHE 数据集（修复空图片崩溃、优化色彩转换、采用安全路径拼接）

import os
import cv2
import shutil

# 🎯 改成高速盘的绝对路径
OLD_DIR = '/home/featurize/work/paper/GC10-DET'
NEW_DIR = '/home/featurize/work/paper/GC10-DET-CLAHE'  # 🚀 直接在固态硬盘里生成增强数据集

# 推荐将 clipLimit 设置在 2.0~3.0 之间，3.0 增强幅度比较大
clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

print("⚡ 正在启动离线 CLAHE 图像增强流，预计耗时几分钟...")
processed_imgs = 0
skipped_imgs = 0

for root, dirs, files in os.walk(OLD_DIR):
    # 过滤掉可能存在的隐藏文件夹（如 .ipynb_checkpoints）
    dirs[:] = [d for d in dirs if not d.startswith('.')]

    for f in files:
        if f.startswith('.'):
            continue  # 跳过隐藏文件

        old_path = os.path.join(root, f)

        # 安全的路径拼接：先算出相对路径，再和 NEW_DIR 拼接
        rel_path = os.path.relpath(root, OLD_DIR)
        new_root = os.path.join(NEW_DIR, rel_path)
        os.makedirs(new_root, exist_ok=True)
        new_path = os.path.join(new_root, f)

        if f.lower().endswith(('.jpg', '.png')):
            img = cv2.imread(old_path)

            # 🎯 修复 1：拦截损坏图片，防止脚本崩溃
            if img is None:
                print(f"⚠️ 警告: 无法读取图像，已跳过 -> {old_path}")
                skipped_imgs += 1
                continue

            # 🎯 修复 2：精简色彩转换，直接 BGR -> LAB -> BGR
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            cl = clahe.apply(l)
            # OpenCV 的 imwrite 默认接收 BGR 格式，直接转回 BGR 即可
            enhanced_bgr = cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2BGR)

            cv2.imwrite(new_path, enhanced_bgr)
            processed_imgs += 1

        elif f.lower().endswith('.xml'):
            # 🎯 修复 3：使用 shutil.copy2 连同文件元数据一起复制
            shutil.copy2(old_path, new_path)

print(f"🎉 离线预增强数据集制作完毕！存放在 {NEW_DIR}")
print(f"✅ 成功处理图片: {processed_imgs} 张 | ⚠️ 跳过坏图: {skipped_imgs} 张")