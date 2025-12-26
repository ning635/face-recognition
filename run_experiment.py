"""
人脸识别系统实验 - 经典机器学习方法
=====================================
任务1: PCA(特征脸/Eigenface) + SVM 人脸识别
任务2: 光照变化鲁棒性提升实验

支持数据集: AR, Feret, Video
用法: python run_experiment.py --dataset ar|feret|video|all

Author: [你的姓名 学号 班级]
"""

import os
import sys
import json
import argparse
import pathlib
import numpy as np
import cv2
import matplotlib.pyplot as plt
from collections import defaultdict
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ============== 配置 ==============
BASE_DIR = pathlib.Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
RESULT_DIR = BASE_DIR / "results"
RESULT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42

# ============== 数据集配置 ==============
DATASET_CONFIG = {
    'ar': {
        'name': 'AR人脸数据集',
        'path': 'ar_raw',
        'img_size': (80, 100),
        'pattern': '*.tif',
        'parse': lambda f: f.stem.split('-')[0],
    },
    'feret': {
        'name': 'Feret人脸数据集',
        'path': 'feret_raw',
        'img_size': (80, 80),
        'pattern': '*.bmp',
        'parse': lambda f: f.stem.split('_')[0],
    },
    'video': {
        'name': 'Video人脸数据集',
        'path': 'video_raw',
        'img_size': (64, 64),
        'pattern': '*.jpg',
        'parse': None,
    }
}

# ============== 数据加载 ==============
def load_dataset(dataset_name, data_path):
    """通用数据集加载函数"""
    config = DATASET_CONFIG.get(dataset_name)
    if config is None:
        print(f"错误: 不支持的数据集 '{dataset_name}'")
        return None, None, None, None
    
    if dataset_name == 'video':
        return load_video_dataset(data_path, config)
    else:
        return load_flat_dataset(data_path, config)

def load_flat_dataset(data_path, config):
    """加载平铺结构的数据集（AR, Feret）"""
    images, labels, label_names = [], [], {}
    
    raw_path = data_path / config['path']
    if not raw_path.exists():
        print(f"错误: 未找到数据集 {raw_path}")
        return None, None, None, None
    
    print(f"加载 {config['name']} 从 {raw_path}...")
    
    all_files = list(raw_path.glob(config['pattern']))
    if not all_files:
        for ext in ['*.bmp', '*.jpg', '*.png', '*.tif']:
            all_files = list(raw_path.glob(ext))
            if all_files:
                break
    
    if not all_files:
        print(f"错误: 未找到图片文件")
        return None, None, None, None
    
    groups = defaultdict(list)
    for f in all_files:
        person_id = config['parse'](f)
        groups[person_id].append(f)
    
    img_size = config['img_size']
    for idx, (person_id, files) in enumerate(sorted(groups.items())):
        label_names[idx] = person_id
        for f in files:
            img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                img = cv2.resize(img, img_size)
                images.append(img)
                labels.append(idx)
    
    print(f"加载完成: {len(images)} 张图片, {len(label_names)} 个人")
    return np.array(images), np.array(labels), label_names, img_size

def load_video_dataset(data_path, config):
    """加载Video数据集（文件夹结构）"""
    images, labels, label_names = [], [], {}
    
    raw_path = data_path / config['path']
    if not raw_path.exists():
        print(f"错误: 未找到数据集 {raw_path}")
        return None, None, None, None
    
    print(f"加载 {config['name']} 从 {raw_path}...")
    
    person_dirs = sorted([d for d in raw_path.iterdir() if d.is_dir()])
    
    img_size = config['img_size']
    for idx, person_dir in enumerate(person_dirs):
        person_id = person_dir.name
        label_names[idx] = person_id
        
        for subfolder in ['train', 'test']:
            sub_path = person_dir / subfolder
            if sub_path.exists():
                files = sorted(sub_path.glob('*.jpg'))
                step = max(1, len(files) // 50)
                sampled_files = files[::step][:50]
                
                for f in sampled_files:
                    img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        img = cv2.resize(img, img_size)
                        images.append(img)
                        labels.append(idx)
    
    print(f"加载完成: {len(images)} 张图片, {len(label_names)} 个人")
    return np.array(images), np.array(labels), label_names, img_size

# ============== 预处理方法 ==============
def preprocess_hist_eq(img):
    """直方图均衡化"""
    return cv2.equalizeHist(img)

def preprocess_clahe(img):
    """自适应直方图均衡化"""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img)

def preprocess_gamma(img, gamma=0.5):
    """Gamma变换"""
    inv_gamma = 1.0 / gamma
    table = np.array([(i / 255.0) ** inv_gamma * 255 for i in range(256)]).astype("uint8")
    return cv2.LUT(img, table)

def simulate_lighting_change(img, factor=0.5):
    """模拟光照变化（变暗）"""
    return np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)

# ============== 特征提取方法 ==============
def extract_raw_pixels(images):
    """原始像素特征"""
    return images.reshape(len(images), -1).astype(np.float32)

def extract_lbp(images, radius=1, n_points=8):
    """LBP特征"""
    from skimage.feature import local_binary_pattern
    features = []
    for img in images:
        lbp = local_binary_pattern(img, n_points, radius, method='uniform')
        hist, _ = np.histogram(lbp.ravel(), bins=n_points + 2, range=(0, n_points + 2), density=True)
        features.append(hist)
    return np.array(features, dtype=np.float32)

# ============== 分类器构建 ==============
def build_pca_svm(n_components=100):
    """PCA + SVM"""
    return Pipeline([
        ('scaler', StandardScaler()),
        ('pca', PCA(n_components=n_components, whiten=True, random_state=RANDOM_STATE)),
        ('svm', SVC(kernel='rbf', C=10, gamma='scale', random_state=RANDOM_STATE))
    ])

def build_pca_knn(n_components=100, k=5):
    """PCA + KNN"""
    return Pipeline([
        ('scaler', StandardScaler()),
        ('pca', PCA(n_components=n_components, whiten=True, random_state=RANDOM_STATE)),
        ('knn', KNeighborsClassifier(n_neighbors=k))
    ])

def build_svm():
    """直接SVM"""
    return Pipeline([
        ('scaler', StandardScaler()),
        ('svm', SVC(kernel='rbf', C=10, gamma='scale', random_state=RANDOM_STATE))
    ])

# ============== 可视化 ==============
def plot_eigenfaces(pca, img_shape, save_path):
    """可视化特征脸"""
    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    for i, ax in enumerate(axes.flat):
        if i < len(pca.components_):
            eigenface = pca.components_[i].reshape(img_shape)
            ax.imshow(eigenface, cmap='gray')
            ax.set_title(f'特征脸 {i+1}')
        ax.axis('off')
    plt.suptitle('PCA提取的前10个特征脸 (Eigenfaces)', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"特征脸可视化已保存: {save_path}")

def plot_preprocessing_demo(images, save_path):
    """可视化预处理效果"""
    sample = images[0]
    
    methods = [
        ("原始图像", sample),
        ("直方图均衡化", preprocess_hist_eq(sample)),
        ("CLAHE", preprocess_clahe(sample)),
        ("Gamma校正", preprocess_gamma(sample, 0.5)),
        ("模拟暗光", simulate_lighting_change(sample, 0.4)),
        ("暗光+均衡化", preprocess_hist_eq(simulate_lighting_change(sample, 0.4))),
    ]
    
    fig, axes = plt.subplots(2, 3, figsize=(10, 7))
    for ax, (name, img) in zip(axes.flat, methods):
        ax.imshow(img, cmap='gray')
        ax.set_title(name)
        ax.axis('off')
    plt.suptitle('光照预处理方法对比', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"预处理演示已保存: {save_path}")

def plot_comparison(results, save_path, title="准确率对比"):
    """绘制对比柱状图"""
    names = list(results.keys())
    values = list(results.values())
    
    colors = plt.cm.Set3(np.linspace(0, 1, len(names)))
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(names, values, color=colors, edgecolor='black', linewidth=1.2)
    
    ax.set_ylim(0, 1.05)
    ax.set_ylabel('准确率 (Accuracy)', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.axhline(y=0.9, color='r', linestyle='--', alpha=0.5, label='90%基准线')
    
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.01, f'{val:.2%}', 
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    plt.xticks(rotation=15, ha='right')
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"对比图已保存: {save_path}")

def plot_confusion_matrix_simple(y_true, y_pred, save_path, title="混淆矩阵"):
    """绘制简化混淆矩阵"""
    cm = confusion_matrix(y_true, y_pred)
    
    max_size = 15
    if cm.shape[0] > max_size:
        cm = cm[:max_size, :max_size]
    
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, cmap='Blues')
    ax.set_xlabel('预测标签')
    ax.set_ylabel('真实标签')
    ax.set_title(title)
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

def plot_dataset_comparison(all_dataset_results, save_path):
    """绘制多数据集对比图"""
    datasets = list(all_dataset_results.keys())
    
    x = np.arange(len(datasets))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # 任务1基线 vs 任务2提升
    baseline_values = [list(all_dataset_results[d]['任务1_PCA_SVM基线'].values())[0] for d in datasets]
    enhanced_values = [all_dataset_results[d]['任务2_预处理提升'].get('直方图均衡化', 0) for d in datasets]
    
    bars1 = ax.bar(x - width/2, baseline_values, width, label='任务1: PCA+SVM(无预处理)', color='#ff7f7f')
    bars2 = ax.bar(x + width/2, enhanced_values, width, label='任务2: +直方图均衡化', color='#7fbf7f')
    
    for bar, val in zip(bars1, baseline_values):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.01, f'{val:.1%}', 
                ha='center', va='bottom', fontsize=9)
    for bar, val in zip(bars2, enhanced_values):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.01, f'{val:.1%}', 
                ha='center', va='bottom', fontsize=9)
    
    ax.set_ylabel('准确率')
    ax.set_title('任务1(基线) vs 任务2(预处理提升) 对比', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels([all_dataset_results[d]['数据集'] for d in datasets])
    ax.legend()
    ax.set_ylim(0, 1.15)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"多数据集对比图已保存: {save_path}")

# ============== 实验函数 ==============
def run_experiment(X_train, X_test, y_train, y_test, clf, name):
    """运行单个实验"""
    print(f"\n[实验] {name}")
    print(f"  训练集: {len(X_train)}, 测试集: {len(X_test)}")
    
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    print(f"  准确率: {acc:.4f} ({acc:.2%})")
    return acc, y_pred

def run_on_dataset(dataset_name, data_dir, result_dir):
    """在指定数据集上运行完整实验"""
    print("\n" + "=" * 60)
    print(f"数据集: {DATASET_CONFIG[dataset_name]['name']}")
    print("=" * 60)
    
    ds_result_dir = result_dir / dataset_name
    ds_result_dir.mkdir(exist_ok=True)
    
    images, labels, label_names, img_size = load_dataset(dataset_name, data_dir)
    if images is None:
        return None
    
    X_train_idx, X_test_idx, y_train, y_test = train_test_split(
        np.arange(len(images)), labels, test_size=0.3, random_state=RANDOM_STATE, stratify=labels
    )
    
    train_images = images[X_train_idx]
    test_images = images[X_test_idx]
    
    print(f"数据划分: 训练 {len(train_images)} / 测试 {len(test_images)}")
    
    plot_preprocessing_demo(images, ds_result_dir / "1_预处理方法对比.png")
    
    n_features = img_size[0] * img_size[1]
    n_samples = len(train_images)
    n_components = min(100, n_samples - 1, n_features)
    print(f"PCA组件数: {n_components}")
    
    # ============== 任务1 ==============
    print("\n--- 任务1: 人脸识别系统设计 (PCA+SVM) ---")
    print("    基础系统，不使用光照预处理")
    
    # 任务1：PCA+SVM基础系统（无预处理）
    X_train_raw = extract_raw_pixels(train_images)
    X_test_raw = extract_raw_pixels(test_images)
    
    clf_pca_svm = build_pca_svm(n_components=n_components)
    acc_baseline, y_pred = run_experiment(X_train_raw, X_test_raw, y_train, y_test, 
                                           clf_pca_svm, "PCA+SVM (无预处理)")
    
    plot_confusion_matrix_simple(y_test, y_pred, ds_result_dir / "2_混淆矩阵_PCA_SVM.png", 
                                  "PCA+SVM 混淆矩阵")
    
    pca_model = clf_pca_svm.named_steps['pca']
    plot_eigenfaces(pca_model, img_size[::-1], ds_result_dir / "3_特征脸Eigenfaces.png")
    
    task1_result = {"PCA+SVM(无预处理)": acc_baseline}
    
    # ============== 任务2 ==============
    print("\n--- 任务2: 光照鲁棒性提升 ---")
    print("    引入预处理方法来提升性能")
    task2_results = {}
    
    # 基线：任务1的结果（无预处理）
    task2_results["无预处理(基线)"] = acc_baseline
    
    # 方法1：直方图均衡化
    X_train_eq = extract_raw_pixels(np.array([preprocess_hist_eq(img) for img in train_images]))
    X_test_eq = extract_raw_pixels(np.array([preprocess_hist_eq(img) for img in test_images]))
    clf = build_pca_svm(n_components=n_components)
    acc, _ = run_experiment(X_train_eq, X_test_eq, y_train, y_test, clf, "直方图均衡化")
    task2_results["直方图均衡化"] = acc
    
    # 方法2：CLAHE
    X_train_clahe = extract_raw_pixels(np.array([preprocess_clahe(img) for img in train_images]))
    X_test_clahe = extract_raw_pixels(np.array([preprocess_clahe(img) for img in test_images]))
    clf = build_pca_svm(n_components=n_components)
    acc, _ = run_experiment(X_train_clahe, X_test_clahe, y_train, y_test, clf, "CLAHE")
    task2_results["CLAHE"] = acc
    
    # 方法3：Gamma校正
    X_train_gamma = extract_raw_pixels(np.array([preprocess_gamma(img, 0.5) for img in train_images]))
    X_test_gamma = extract_raw_pixels(np.array([preprocess_gamma(img, 0.5) for img in test_images]))
    clf = build_pca_svm(n_components=n_components)
    acc, _ = run_experiment(X_train_gamma, X_test_gamma, y_train, y_test, clf, "Gamma校正")
    task2_results["Gamma校正"] = acc
    
    plot_comparison(task2_results, ds_result_dir / "4_任务2_预处理提升对比.png",
                   f"{dataset_name.upper()}: 预处理方法对识别率的提升")
    
    all_results = {
        "数据集": DATASET_CONFIG[dataset_name]['name'],
        "样本数": len(images),
        "人数": len(label_names),
        "任务1_PCA_SVM基线": task1_result,
        "任务2_预处理提升": task2_results
    }
    
    with open(ds_result_dir / "实验结果.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    
    return all_results

def main():
    parser = argparse.ArgumentParser(description='人脸识别系统实验')
    parser.add_argument('--dataset', type=str, default='all',
                       choices=['ar', 'feret', 'video', 'all'],
                       help='选择数据集: ar, feret, video, 或 all')
    args = parser.parse_args()
    
    print("=" * 60)
    print("人脸识别系统实验 - 经典机器学习方法")
    print("=" * 60)
    
    all_results = {}
    
    if args.dataset == 'all':
        datasets = ['ar', 'feret', 'video']
    else:
        datasets = [args.dataset]
    
    for ds in datasets:
        result = run_on_dataset(ds, DATA_DIR, RESULT_DIR)
        if result:
            all_results[ds] = result
    
    if len(all_results) > 1:
        plot_dataset_comparison(all_results, RESULT_DIR / "多数据集对比.png")
        
        with open(RESULT_DIR / "汇总结果.json", "w", encoding="utf-8") as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)
    
    print("\n" + "=" * 60)
    print("实验完成！")
    print("=" * 60)
    
    for ds, result in all_results.items():
        print(f"\n【{result['数据集']}】")
        print(f"  样本: {result['样本数']}, 人数: {result['人数']}")
        baseline = list(result['任务1_PCA_SVM基线'].values())[0]
        enhanced = result['任务2_预处理提升']['直方图均衡化']
        print(f"  任务1 PCA+SVM(无预处理): {baseline:.2%}")
        print(f"  任务2 +直方图均衡化: {enhanced:.2%} (提升 +{(enhanced-baseline)*100:.2f}%)")
    
    print(f"\n结果保存在: {RESULT_DIR}")

if __name__ == "__main__":
    main()
