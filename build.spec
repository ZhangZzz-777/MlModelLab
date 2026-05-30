# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller 打包配置 - ML Model Lab v2.0
独立 exe 打包，包含所有 Python 环境依赖
"""

import sys
import os
from pathlib import Path

block_cipher = None

# Python 安装路径
PYTHON_SITE = r"C:\Users\Lenovo\AppData\Local\Programs\Python\Python313\Lib\site-packages"
USER_SITE = r"C:\Users\Lenovo\AppData\Roaming\Python\Python313\site-packages"

print(f"[INFO] PYTHON_SITE: {PYTHON_SITE}")
print(f"[INFO] USER_SITE: {USER_SITE}")

# ==========================================
# 二进制文件 (DLL)
# ==========================================
binaries = []

# XGBoost DLL
xgboost_dll = os.path.join(PYTHON_SITE, 'xgboost', 'lib', 'xgboost.dll')
if os.path.exists(xgboost_dll):
    binaries.append((xgboost_dll, 'xgboost/lib'))
    print(f"[INFO] Added xgboost.dll")

# LightGBM DLL
lightgbm_dll = os.path.join(PYTHON_SITE, 'lightgbm', 'bin', 'lib_lightgbm.dll')
if os.path.exists(lightgbm_dll):
    binaries.append((lightgbm_dll, 'lightgbm/bin'))
    print(f"[INFO] Added lib_lightgbm.dll")

# scipy DLLs (sklearn 依赖)
scipy_path = os.path.join(PYTHON_SITE, 'scipy')
if os.path.exists(scipy_path):
    for root, dirs, files in os.walk(os.path.join(scipy_path, '.libs')):
        for f in files:
            if f.endswith('.dll'):
                src = os.path.join(root, f)
                binaries.append((src, os.path.relpath(root, PYTHON_SITE)))
    print(f"[INFO] Added scipy DLLs")

# numpy DLLs
numpy_path = os.path.join(PYTHON_SITE, 'numpy')
numpy_libs = os.path.join(numpy_path, '.libs')
if os.path.exists(numpy_libs):
    for f in os.listdir(numpy_libs):
        if f.endswith('.dll'):
            binaries.append((os.path.join(numpy_libs, f), 'numpy/.libs'))
    print(f"[INFO] Added numpy DLLs")

# ==========================================
# 数据文件
# ==========================================
datas = []

# CustomTkinter 主题文件
for site in [USER_SITE, PYTHON_SITE]:
    ctk_path = os.path.join(site, 'customtkinter')
    if os.path.exists(ctk_path):
        datas.append((ctk_path, 'customtkinter'))
        print(f"[INFO] Added customtkinter from {site}")
        break

# XGBoost 完整包（含 VERSION 文件）
xgboost_path = os.path.join(PYTHON_SITE, 'xgboost')
if os.path.exists(xgboost_path):
    datas.append((xgboost_path, 'xgboost'))
    # 确保 VERSION 文件被显式包含
    ver_file = os.path.join(xgboost_path, 'VERSION')
    if os.path.exists(ver_file):
        datas.append((ver_file, 'xgboost'))
        print(f"[INFO] Added xgboost VERSION file")
    print(f"[INFO] Added xgboost package")

# LightGBM 完整包（含 DLL + VERSION.txt）
lightgbm_path = os.path.join(PYTHON_SITE, 'lightgbm')
if os.path.exists(lightgbm_path):
    datas.append((lightgbm_path, 'lightgbm'))
    ver_file = os.path.join(lightgbm_path, 'VERSION.txt')
    if os.path.exists(ver_file):
        datas.append((ver_file, 'lightgbm'))
        print(f"[INFO] Added lightgbm VERSION.txt")
    print(f"[INFO] Added lightgbm package")

# algorithms 算法配置目录（4 个子目录）
if os.path.exists('algorithms'):
    datas.append(('algorithms', 'algorithms'))
    print(f"[INFO] Added algorithms/")

# ==========================================
# 隐藏导入
# ==========================================
hiddenimports = [
    # 核心依赖
    'pandas', 'numpy', 'joblib', 'openpyxl', 'scipy',
    'PIL',  # matplotlib 依赖

    # sklearn 全套模块
    'sklearn',
    'sklearn.base', 'sklearn.utils', 'sklearn.utils._typedefs',
    'sklearn.neighbors', 'sklearn.tree', 'sklearn.ensemble', 'sklearn.ensemble._hist_gradient_boosting',
    'sklearn.neural_network', 'sklearn.svm', 'sklearn.linear_model',
    'sklearn.preprocessing', 'sklearn.impute', 'sklearn.compose', 'sklearn.pipeline',
    'sklearn.metrics', 'sklearn.metrics._pairwise_distances_reduction',
    'sklearn.multioutput', 'sklearn.model_selection',
    'sklearn.cluster', 'sklearn.decomposition', 'sklearn.manifold', 'sklearn.mixture',
    'sklearn.feature_selection',

    # matplotlib
    'matplotlib', 'matplotlib.backends.backend_tkagg',

    # CustomTkinter
    'customtkinter',

    # XGBoost / LightGBM
    'xgboost', 'xgboost.sklearn',
    'lightgbm', 'lightgbm.sklearn',

    # UMAP
    'umap',

    # 算法模块（新版子目录结构）
    'algorithms', 'algorithms.base',
    'algorithms.classification',
    'algorithms.classification.svm', 'algorithms.classification.decision_tree',
    'algorithms.classification.random_forest', 'algorithms.classification.knn',
    'algorithms.classification.neural_network', 'algorithms.classification.xgboost',
    'algorithms.classification.lightgbm', 'algorithms.classification.gbdt',
    'algorithms.classification.adaboost',
    'algorithms.regression',
    'algorithms.regression.svm', 'algorithms.regression.decision_tree',
    'algorithms.regression.random_forest', 'algorithms.regression.knn',
    'algorithms.regression.mlp', 'algorithms.regression.deep_mlp',
    'algorithms.regression.xgboost', 'algorithms.regression.lightgbm',
    'algorithms.regression.gbdt', 'algorithms.regression.adaboost',
    'algorithms.regression.bayesian_ridge',
    'algorithms.clustering',
    'algorithms.clustering.kmeans', 'algorithms.clustering.hierarchical',
    'algorithms.clustering.dbscan', 'algorithms.clustering.gaussian_mixture',
    'algorithms.clustering.spectral',
    'algorithms.dimensionality_reduction',
    'algorithms.dimensionality_reduction.pca',
    'algorithms.dimensionality_reduction.tsne',
    'algorithms.dimensionality_reduction.umap',

    # 应用模块
    'time_series',
]

print(f"[INFO] Total binaries: {len(binaries)} items")
print(f"[INFO] Total datas: {len(datas)} items")
print(f"[INFO] Total hiddenimports: {len(hiddenimports)} items")

# ==========================================
# PyInstaller Analysis
# ==========================================
a = Analysis(
    ['main.py'],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        'PyQt5', 'PyQt6', 'PySide2', 'PySide6',
        'IPython', 'jupyter', 'notebook',
        'torch', 'tensorflow', 'keras',
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name='MLModelLab',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    icon=None,
)

coll = COLLECT(
    exe, a.binaries, a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='MLModelLab',
)
