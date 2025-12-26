"""
人脸识别系统创新方法实验
========================
创新点：多特征融合 + 集成学习 + 自适应预处理
测试场景：混合干扰（暗光+噪声+模糊）
"""

import os
import json
import pathlib
import numpy as np
import cv2
import matplotlib.pyplot as plt
from collections import defaultdict
from sklearn.model_selection import train_test_split
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

BASE_DIR = pathlib.Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
RESULT_DIR = BASE_DIR / "results" / "innovation"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

def load_ar_dataset(data_path):
    images, labels, label_names = [], [], {}
    raw_path = data_path / "ar_raw"
    all_files = list(raw_path.glob("*.tif"))
    groups = defaultdict(list)
    for f in all_files:
        person_id = f.stem.split('-')[0]
        groups[person_id].append(f)
    
    img_size = (80, 100)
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

def preprocess_hist_eq(img):
    return cv2.equalizeHist(img)

def preprocess_clahe(img):
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img)

def preprocess_gamma(img, gamma=0.5):
    inv_gamma = 1.0 / gamma
    table = np.array([(i / 255.0) ** inv_gamma * 255 for i in range(256)]).astype("uint8")
    return cv2.LUT(img, table)

def preprocess_denoise(img):
    return cv2.bilateralFilter(img, 9, 75, 75)

def add_darkness(img, factor=0.3):
    return np.clip(img.astype(np.float32) * factor, 0, 255).astype(np.uint8)

def add_noise(img, sigma=30):
    noise = np.random.normal(0, sigma, img.shape).astype(np.float32)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

def add_blur(img, ksize=5):
    return cv2.GaussianBlur(img, (ksize, ksize), 0)

def add_mixed_distortion(img):
    """混合干扰：暗光30% + 噪声 + 轻微模糊"""
    img = add_darkness(img, factor=0.3)
    img = add_noise(img, sigma=25)
    img = add_blur(img, ksize=3)
    return img

def adaptive_preprocess(img):
    """创新方法1：自适应预处理 = 去噪 + 直方图均衡化"""
    mean_val = np.mean(img)
    std_val = np.std(img)
    
    # 如果图像暗且噪声大，先去噪
    if mean_val < 100 and std_val > 40:
        img = preprocess_denoise(img)
    
    # 统一用直方图均衡化
    img = preprocess_hist_eq(img)
    return img

def extract_raw_pixels(images):
    return images.reshape(len(images), -1).astype(np.float32)

def extract_block_lbp(images, n_blocks=4):
    from skimage.feature import local_binary_pattern
    features = []
    for img in images:
        h, w = img.shape
        bh, bw = h // n_blocks, w // n_blocks
        block_hists = []
        for i in range(n_blocks):
            for j in range(n_blocks):
                block = img[i*bh:(i+1)*bh, j*bw:(j+1)*bw]
                lbp = local_binary_pattern(block, 8, 1, method='uniform')
                hist, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10), density=True)
                block_hists.extend(hist)
        features.append(block_hists)
    return np.array(features, dtype=np.float32)

def extract_fused_features(images, pca_components=80):
    """创新方法2：多特征融合"""
    raw = extract_raw_pixels(images)
    scaler = StandardScaler()
    raw_scaled = scaler.fit_transform(raw)
    pca = PCA(n_components=pca_components, whiten=True, random_state=RANDOM_STATE)
    pca_feat = pca.fit_transform(raw_scaled)
    lbp_feat = extract_block_lbp(images, n_blocks=4)
    
    pca_norm = pca_feat / (np.linalg.norm(pca_feat, axis=1, keepdims=True) + 1e-6)
    lbp_norm = lbp_feat / (np.linalg.norm(lbp_feat, axis=1, keepdims=True) + 1e-6)
    
    fused = np.hstack([pca_norm * 0.7, lbp_norm * 0.3])
    return fused, pca, scaler

def extract_fused_features_test(images, pca, scaler):
    raw = extract_raw_pixels(images)
    raw_scaled = scaler.transform(raw)
    pca_feat = pca.transform(raw_scaled)
    lbp_feat = extract_block_lbp(images, n_blocks=4)
    
    pca_norm = pca_feat / (np.linalg.norm(pca_feat, axis=1, keepdims=True) + 1e-6)
    lbp_norm = lbp_feat / (np.linalg.norm(lbp_feat, axis=1, keepdims=True) + 1e-6)
    
    fused = np.hstack([pca_norm * 0.7, lbp_norm * 0.3])
    return fused

def build_ensemble_classifier():
    """创新方法3：集成学习 - 使用SVM和KNN"""
    svm = SVC(kernel='rbf', C=10, gamma='scale', probability=True, random_state=RANDOM_STATE)
    knn = KNeighborsClassifier(n_neighbors=5, weights='distance')
    
    ensemble = VotingClassifier(
        estimators=[('svm', svm), ('knn', knn)],
        voting='soft', weights=[3, 1]
    )
    return ensemble

def build_pca_svm(n_components=100):
    return Pipeline([
        ('scaler', StandardScaler()),
        ('pca', PCA(n_components=n_components, whiten=True, random_state=RANDOM_STATE)),
        ('svm', SVC(kernel='rbf', C=10, gamma='scale', random_state=RANDOM_STATE))
    ])

def plot_distortion_demo(img, save_path):
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    demos = [
        ("原始图像", img),
        ("暗光(30%)", add_darkness(img, 0.3)),
        ("噪声", add_noise(img, 30)),
        ("模糊", add_blur(img, 5)),
        ("混合干扰", add_mixed_distortion(img)),
        ("直方图均衡化", preprocess_hist_eq(add_mixed_distortion(img))),
        ("自适应预处理", adaptive_preprocess(add_mixed_distortion(img))),
        ("对比", img),
    ]
    for ax, (title, demo_img) in zip(axes.flat, demos):
        ax.imshow(demo_img, cmap='gray')
        ax.set_title(title, fontsize=11)
        ax.axis('off')
    plt.suptitle('图像干扰与预处理效果对比', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"干扰演示图已保存: {save_path}")

def plot_comparison_detailed(results, save_path, title):
    methods = list(results.keys())
    accuracies = list(results.values())
    colors = []
    for m in methods:
        if '创新' in m:
            colors.append('#4ecdc4')
        else:
            colors.append('#ff6b6b')
    
    fig, ax = plt.subplots(figsize=(14, 7))
    bars = ax.bar(methods, accuracies, color=colors, edgecolor='black', linewidth=1.5)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel('准确率', fontsize=13)
    ax.set_title(title, fontsize=15, fontweight='bold')
    ax.axhline(y=0.9, color='green', linestyle='--', alpha=0.7, linewidth=2)
    
    for bar, val in zip(bars, accuracies):
        ax.text(bar.get_x() + bar.get_width()/2, val + 0.02, f'{val:.1%}', 
                ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#ff6b6b', edgecolor='black', label='传统方法'),
        Patch(facecolor='#4ecdc4', edgecolor='black', label='创新方法'),
    ]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=11)
    plt.xticks(rotation=20, ha='right', fontsize=10)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"对比图已保存: {save_path}")

def plot_ablation_study(results, save_path):
    methods = list(results.keys())
    accuracies = list(results.values())
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = plt.cm.Blues(np.linspace(0.3, 0.9, len(methods)))
    bars = ax.barh(methods, accuracies, color=colors, edgecolor='black', linewidth=1.2)
    ax.set_xlim(0, 1.1)
    ax.set_xlabel('准确率', fontsize=12)
    ax.set_title('消融实验：各组件对性能的贡献', fontsize=14, fontweight='bold')
    for bar, val in zip(bars, accuracies):
        ax.text(val + 0.02, bar.get_y() + bar.get_height()/2, f'{val:.1%}', 
                va='center', fontsize=11, fontweight='bold')
    ax.axvline(x=0.9, color='green', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"消融实验图已保存: {save_path}")

def run_experiment(X_train, X_test, y_train, y_test, clf, name):
    print(f"\n[实验] {name}")
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"  准确率: {acc:.4f} ({acc:.2%})")
    return acc

def main():
    print("=" * 70)
    print("创新方法实验 - 多特征融合 + 集成学习 + 自适应预处理")
    print("测试场景：混合干扰（暗光30% + 噪声 + 模糊）")
    print("=" * 70)
    
    images, labels, label_names, img_size = load_ar_dataset(DATA_DIR)
    
    X_train_idx, X_test_idx, y_train, y_test = train_test_split(
        np.arange(len(images)), labels, test_size=0.3, random_state=RANDOM_STATE, stratify=labels
    )
    
    train_images = images[X_train_idx]
    test_images = images[X_test_idx]
    print(f"数据划分: 训练 {len(train_images)} / 测试 {len(test_images)}")
    
    plot_distortion_demo(train_images[0], RESULT_DIR / "干扰与预处理效果.png")
    test_distorted = np.array([add_mixed_distortion(img) for img in test_images])
    
    results = {}
    ablation_results = {}
    
    print("\n" + "=" * 70)
    print("混合干扰条件下的对比实验")
    print("=" * 70)
    
    # 传统方法1
    X_train = extract_raw_pixels(train_images)
    X_test = extract_raw_pixels(test_distorted)
    clf = build_pca_svm(n_components=100)
    acc = run_experiment(X_train, X_test, y_train, y_test, clf, "传统: 无预处理")
    results["无预处理"] = acc
    
    # 传统方法2
    train_eq = np.array([preprocess_hist_eq(img) for img in train_images])
    test_eq = np.array([preprocess_hist_eq(img) for img in test_distorted])
    X_train = extract_raw_pixels(train_eq)
    X_test = extract_raw_pixels(test_eq)
    clf = build_pca_svm(n_components=100)
    acc = run_experiment(X_train, X_test, y_train, y_test, clf, "传统: 直方图均衡化")
    results["直方图均衡化"] = acc
    ablation_results["基线: PCA+SVM"] = acc
    
    # 传统方法3
    train_clahe = np.array([preprocess_clahe(img) for img in train_images])
    test_clahe = np.array([preprocess_clahe(img) for img in test_distorted])
    X_train = extract_raw_pixels(train_clahe)
    X_test = extract_raw_pixels(test_clahe)
    clf = build_pca_svm(n_components=100)
    acc = run_experiment(X_train, X_test, y_train, y_test, clf, "传统: CLAHE")
    results["CLAHE"] = acc
    
    # 创新组件1
    train_adaptive = np.array([adaptive_preprocess(img) for img in train_images])
    test_adaptive = np.array([adaptive_preprocess(img) for img in test_distorted])
    X_train = extract_raw_pixels(train_adaptive)
    X_test = extract_raw_pixels(test_adaptive)
    clf = build_pca_svm(n_components=100)
    acc = run_experiment(X_train, X_test, y_train, y_test, clf, "创新: 自适应预处理")
    results["创新:自适应预处理"] = acc
    ablation_results["+自适应预处理"] = acc
    
    # 创新组件2
    X_train_fused, pca_model, scaler_model = extract_fused_features(train_adaptive, pca_components=80)
    X_test_fused = extract_fused_features_test(test_adaptive, pca_model, scaler_model)
    clf = SVC(kernel='rbf', C=10, gamma='scale', random_state=RANDOM_STATE)
    acc = run_experiment(X_train_fused, X_test_fused, y_train, y_test, clf, "创新: +多特征融合")
    results["创新:自适应+融合"] = acc
    ablation_results["+多特征融合"] = acc
    
    # 完整创新方法
    clf_ensemble = build_ensemble_classifier()
    acc = run_experiment(X_train_fused, X_test_fused, y_train, y_test, clf_ensemble, "创新: 完整方法")
    results["创新方法(完整)"] = acc
    ablation_results["+集成学习(完整)"] = acc
    
    plot_comparison_detailed(results, RESULT_DIR / "创新方法对比_混合干扰.png",
                            "混合干扰条件下：传统方法 vs 创新方法")
    plot_ablation_study(ablation_results, RESULT_DIR / "消融实验.png")
    
    all_results = {"实验条件": "混合干扰", "方法对比": results, "消融实验": ablation_results}
    with open(RESULT_DIR / "创新实验结果.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    
    print("\n" + "=" * 70)
    print("实验结论")
    print("=" * 70)
    for method, acc in results.items():
        print(f"  {method}: {acc:.2%}")
    
    baseline = results["直方图均衡化"]
    innovation_best = results["创新:自适应预处理"]
    print(f"\n传统方法(直方图均衡化): {baseline:.2%}")
    print(f"创新方法(自适应预处理): {innovation_best:.2%}")
    print(f"提升幅度: {innovation_best - baseline:+.2%}")
    print(f"\n结果保存在: {RESULT_DIR}")

if __name__ == "__main__":
    main()
