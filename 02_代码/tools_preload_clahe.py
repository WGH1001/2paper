# -*- coding = utf-8 -*-
# Author: 魏光辉
# File : tools_preload_clahe.py

import os
import cv2

# OLD_DIR = 'GC10-DET'
# NEW_DIR = 'GC10-DET-CLAHE'  # 🚀 生成一个全自动离线增强好的数据集

# 🎯 改成高速盘的绝对路径
OLD_DIR = '/home/featurize/work/paper/GC10-DET'
NEW_DIR = '/home/featurize/work/paper/GC10-DET-CLAHE'  # 🚀 直接在固态硬盘里生成增强数据集

clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))

print("⚡ 正在启动离线 CLAHE 图像增强流，预计耗时 1 分钟...")
for root, dirs, files in os.walk(OLD_DIR):
    for f in files:
        if f.lower().endswith(('.jpg', '.png', '.xml')):  # 同时兼容图片和标签
            old_path = os.path.join(root, f)
            # 全自动构建新路径
            new_root = root.replace(OLD_DIR, NEW_DIR, 1)
            os.makedirs(new_root, exist_ok=True)
            new_path = os.path.join(new_root, f)

            if f.lower().endswith(('.jpg', '.png')):
                img = cv2.imread(old_path)
                lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                cl = clahe.apply(l)
                enhanced_img = cv2.cvtColor(cv2.merge((cl, a, b)), cv2.COLOR_LAB2RGB)
                cv2.imwrite(new_path, cv2.cvtColor(enhanced_img, cv2.COLOR_RGB2BGR))
            else:
                # xml 标签文件直接复制过去
                with open(old_path, 'rb') as sf:
                    with open(new_path, 'wb') as df: df.write(sf.read())

print("🎉 离线预增强数据集制作完毕！存放在 GC10-DET-CLAHE 文件夹！")