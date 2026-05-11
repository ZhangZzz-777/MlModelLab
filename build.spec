# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller打包配置 - ML Model Lab
独立exe打包，包含所有Python环境
"""

import sys
import os
from pathlib import Path

block_cipher = None

# 直接指定Python安装目录的site-packages（系统级）
PYTHON_SITE = r"C:\Users\Lenovo\AppData\Local\Programs\Python\Python313\Lib\site-packages"
USER_SITE = r"C:\Users\Lenovo\AppData\Roaming\Python\Python313\site-packages"

print(f"[INFO] PYTHON_SITE: {PYTHON_SITE}")
print(f"[INFO] USER_SITE: {USER_SITE}")

# 需要包含的二进制文件（DLL） - 必须先定义！
binaries = []

# 需要包含的数据文件
datas = []

# CustomTkinter主题文件（用户级）
customtkinter_path = os.path.join(USER_SITE, 'customtkinter')
if os.path.exists(customtkinter_path):
    datas.append((customtkinter_path, 'customtkinter'))
    print(f"[INFO] Added customtkinter from USER_SITE")

# algorithms算法配置目录
if os.path.exists('algorithms'):
    datas.append(('algorithms', 'algorithms'))
    print(f"[INFO] Added algorithms")

# XGBoost - 整个目录 + 手动添加DLL确保正确位置
xgboost_path = os.path.join(PYTHON_SITE, 'xgboost')
if os.path.exists(xgboost_path):
    datas.append((xgboost_path, 'xgboost'))
    print(f"[INFO] Added xgboost package from PYTHON_SITE")
xgboost_dll_src = os.path.join(PYTHON_SITE, 'xgboost', 'lib', 'xgboost.dll')
if os.path.exists(xgboost_dll_src):
    binaries.append((xgboost_dll_src, 'xgboost/lib'))
    print(f"[INFO] Added xgboost.dll")

# LightGBM - 整个目录 + DLL
lightgbm_path = os.path.join(PYTHON_SITE, 'lightgbm')
if os.path.exists(lightgbm_path):
    datas.append((lightgbm_path, 'lightgbm'))
    print(f"[INFO] Added lightgbm package from PYTHON_SITE")
lightgbm_dll_src = os.path.join(PYTHON_SITE, 'lightgbm', 'bin', 'lib_lightgbm.dll')
if os.path.exists(lightgbm_dll_src):
    binaries.append((lightgbm_dll_src, 'lightgbm/bin'))
    print(f"[INFO] Added lib_lightgbm.dll")

# 需要隐藏导入的模块
hiddenimports = [
    # 核心依赖
    'pandas', 'numpy', 'joblib', 'openpyxl',

    # sklearn模块
    'sklearn', 'sklearn.neighbors', 'sklearn.tree', 'sklearn.ensemble',
    'sklearn.neural_network', 'sklearn.svm', 'sklearn.linear_model',
    'sklearn.preprocessing', 'sklearn.impute', 'sklearn.compose', 'sklearn.pipeline',
    'sklearn.metrics', 'sklearn.utils', 'sklearn.multioutput',

    # matplotlib
    'matplotlib', 'matplotlib.backends.backend_tkagg',

    # CustomTkinter
    'customtkinter',

    # XGBoost和LightGBM
    'xgboost', 'lightgbm',

    # algorithms模块
    'algorithms', 'algorithms.xgboost', 'algorithms.lightgbm',
    'algorithms.gbdt', 'algorithms.adaboost', 'algorithms.random_forest',
    'algorithms.decision_tree', 'algorithms.mlp', 'algorithms.deep_mlp',
    'algorithms.knn', 'algorithms.svm', 'algorithms.bayesian_ridge',
]

print(f"[INFO] Total datas: {len(datas)} items")
print(f"[INFO] Total binaries: {len(binaries)} items")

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
        # 排除不需要的大型库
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
    console=False,  # 不显示控制台窗口
    disable_windowed_traceback=False,
    icon=None,  # 可添加图标文件路径
)

coll = COLLECT(
    exe, a.binaries, a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name='MLModelLab',
)