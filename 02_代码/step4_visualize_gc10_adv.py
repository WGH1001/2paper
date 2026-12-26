# -*- coding = utf-8 -*-
# Time : 2026/5/25
# Author: 魏光辉
# File : step4_visualize_gc10_adv.py
# Software: PyCharm

import pandas as pd
import matplotlib.pyplot as plt
import os

# ==========================================
# 📊 1. 自动抓取高阶消融日志 (填入你明天跑出来的文件名)
# ==========================================
files = {
    '1. Baseline (CE)': 'log_GC10_ResNet18_None_NoCLAHE_CE.csv',
    '2. + Focal Loss': 'log_GC10_ResNet18_None_NoCLAHE_Focal.csv',
    '3. + Focal + CLAHE': 'log_GC10_ResNet18_None_CLAHE_Focal.csv',
    '4. Focal + CLAHE + CBAM (Ours)': 'log_GC10_ResNet18_CBAM_CLAHE_Focal.csv'
}

colors = {
    '1. Baseline (CE)': '#95a5a6',  # 灰色
    '2. + Focal Loss': '#3498db',  # 蓝色
    '3. + Focal + CLAHE': '#f39c12',  # 橙色
    '4. Focal + CLAHE + CBAM (Ours)': '#e74c3c'  # 核心红色加粗
}

data = {}
for label, file_name in files.items():
    if os.path.exists(file_name):
        data[label] = pd.read_csv(file_name)
    else:
        print(f"⚠️ 暂未找到 {file_name}")

if len(data) > 0:
    plt.figure(figsize=(10, 7))
    for label, df in data.items():
        lw = 3.5 if 'Ours' in label else 2.0
        # 兼容不同脚本吐出来的列名
        col_name = 'F1_Score' if 'F1_Score' in df.columns else 'F1-Score'
        plt.plot(df['Epoch'], df[col_name], label=label, color=colors[label], linewidth=lw)

    plt.title('GC10-DET (1:12 Imbalance) Step-by-Step Optimization', fontsize=15, fontweight='bold')
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Macro F1-Score (%)', fontsize=12)
    plt.legend(fontsize=12, loc='lower right')
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    save_path = 'GC10_Advanced_Ablation.png'
    plt.savefig(save_path, dpi=300)
    print(f"\n🎉 完美！阶梯式高阶消融图已保存至: {save_path}")
    plt.show()