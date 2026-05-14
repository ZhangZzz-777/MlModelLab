"""
GUI应用模块 - CustomTkinter现代风格版（优化版）
实现专业级机器学习训练界面
"""

import os
# 设置环境变量消除joblib警告
os.environ['LOKY_MAX_CPU_COUNT'] = '4'

import matplotlib
matplotlib.use('TkAgg')
matplotlib.rc("font", family='Microsoft YaHei')

import customtkinter as ctk
import tkinter as tk
import tkinter.ttk as ttk
from tkinter import filedialog
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import numpy as np
import threading

from data_handler import DataHandler
from model_handler import ModelHandler, TrainingCancelled

# 动态加载算法配置
from algorithms import ALGO_CONFIGS, GLOBAL_ITER_MAPPING

# 转换为UI兼容格式
ALGO_CONFIG = {}
for algo_name, config in ALGO_CONFIGS.items():
    ALGO_CONFIG[algo_name] = {
        'params': config.get('params', {}),
        'description': config.get('description', ''),
        'is_neural_network': config.get('is_neural_network', False),
        'default_layers': config.get('default_layers', 2),
        'default_neurons': config.get('default_neurons', [100, 50]),
    }


# ========== 颜色配置 ==========
COLORS = {
    'title': '#2D3436',        # 标题深色
    'text': '#374151',         # 正文
    'hint': '#9CA3AF',         # 占位提示（更淡）
    'primary': '#007AFF',      # 主色蓝
    'success': '#10B981',      # 成功绿
    'warning': '#F59E0B',      # 警告橙
    'card_bg': '#F3F4F6',      # 卡片背景（比主背景深一点）
    'selected_input': '#EEF2FF',   # 输入选中背景
    'selected_output': '#ECFDF5',  # 输出选中背景
}


# ========== 算法配置已迁移至 algorithms/ 模块 ==========
# 新增算法只需在 algorithms/ 目录下创建新配置文件
# 系统将自动加载，无需修改本文件


class ModernMetricsCard(ctk.CTkFrame):
    """现代风格指标卡片（带背景色块）"""

    def __init__(self, master, title, metric_type="neutral", **kwargs):
        super().__init__(master, fg_color=COLORS['card_bg'], corner_radius=8,
                         width=120, height=80, **kwargs)
        self.pack_propagate(False)

        self.metric_type = metric_type
        self.has_value = False

        inner = ctk.CTkFrame(self, fg_color="#FFFFFF", corner_radius=6)
        inner.pack(fill=tk.BOTH, expand=True, padx=3, pady=3)

        self.title_label = ctk.CTkLabel(
            inner, text=title,
            font=ctk.CTkFont("Microsoft YaHei", size=11, weight="bold"),
            text_color=COLORS['title']
        )
        self.title_label.pack(pady=(8, 2))

        self.value_label = ctk.CTkLabel(
            inner, text="--",
            font=ctk.CTkFont("Microsoft YaHei", size=22, weight="bold"),
            text_color=COLORS['hint']
        )
        self.value_label.pack(pady=(0, 8))

    def set_title(self, title):
        """动态更新卡片标题（用于分类/回归切换）"""
        self.title_label.configure(text=title)

    def set_value(self, value):
        """设置数值并改变颜色"""
        self.has_value = True

        # 根据指标类型设置颜色
        if self.metric_type == "r2":
            # R² >= 0.8 优秀绿色，>= 0.6 良好蓝色，< 0.6 需改进橙色
            if value >= 0.8:
                color = COLORS['success']
            elif value >= 0.6:
                color = COLORS['primary']
            else:
                color = COLORS['warning']
        else:
            # MAE、RMSE用蓝色
            color = COLORS['primary']

        self.value_label.configure(text=f"{value:.4f}", text_color=color)


class FeatureRow(ctk.CTkFrame):
    """特征选择行（选中高亮，严格对齐）"""

    def __init__(self, master, feature_name, on_change_callback, **kwargs):
        super().__init__(master, fg_color="transparent", corner_radius=4, **kwargs)

        self.feature_name = feature_name
        self.on_change = on_change_callback

        # 特征名（固定宽度截断24字符，保证对齐）
        display_name = feature_name if len(feature_name) <= 24 else feature_name[:24] + ".."

        self.name_label = ctk.CTkLabel(
            self, text=display_name,
            font=ctk.CTkFont("Microsoft YaHei", size=13),
            anchor="w", text_color=COLORS['text'],
            width=200  # 固定宽度确保对齐
        )
        self.name_label.pack(side=tk.LEFT, padx=(8, 0))

        # 右侧固定区域：X勾选框 + Y勾选框（padding与表头一致）
        right_fixed = ctk.CTkFrame(self, fg_color="transparent")
        right_fixed.pack(side=tk.RIGHT, padx=(0, 16))  # 预留滚动条宽度

        # X输入复选框（只显示勾选框，无文字）
        self.input_var = tk.BooleanVar()
        self.input_cb = ctk.CTkCheckBox(
            right_fixed, text="", variable=self.input_var,
            width=20, checkbox_width=16, checkbox_height=16,
            command=self._on_check,
            fg_color=COLORS['primary'], hover_color="#005BB7",
            border_color="#D1D5DB", corner_radius=3
        )
        self.input_cb.pack(side=tk.LEFT, padx=(0, 8))

        # Y输出复选框（只显示勾选框，无文字）
        self.output_var = tk.BooleanVar()
        self.output_cb = ctk.CTkCheckBox(
            right_fixed, text="", variable=self.output_var,
            width=20, checkbox_width=16, checkbox_height=16,
            command=self._on_check,
            fg_color=COLORS['success'], hover_color="#059669",
            border_color="#D1D5DB", corner_radius=3
        )
        self.output_cb.pack(side=tk.LEFT)

    def _on_check(self):
        self._update_style()
        self.on_change()

    def _update_style(self):
        """选中时改变背景色"""
        is_input = self.input_var.get()
        is_output = self.output_var.get()

        # 背景色（不显示文字标签）
        if is_input and is_output:
            self.configure(fg_color="#E0E7FF")  # 混合色
        elif is_input:
            self.configure(fg_color=COLORS['selected_input'])
        elif is_output:
            self.configure(fg_color=COLORS['selected_output'])
        else:
            self.configure(fg_color="transparent")

    def get_state(self):
        return {'input': self.input_var.get(), 'output': self.output_var.get()}


class MLTrainingApp:
    """KNN模型训练应用"""

    def __init__(self):
        ctk.set_appearance_mode("light")
        ctk.set_default_color_theme("blue")

        self.root = ctk.CTk()
        self.root.title("ML Model Lab")
        self.root.geometry("1100x750")
        self.root.configure(fg_color="#F0F2F5")

        self.data_handler = DataHandler()
        self.model_handler = ModelHandler()

        self.file_path = None
        self.input_features = []
        self.output_features = []
        self.metrics = None
        self.feature_rows = {}
        self.current_algo = sorted(ALGO_CONFIG.keys())[0]  # 字典序第一个算法
        self.param_widgets = {}

        # 时间序列状态
        self.is_time_series = False
        self._ts_last_window = None  # 训练后保存的最后 lag_window 行
        self._has_external_vars = False  # 输入特征 ≠ 输出特征（外生变量标记）
        self._training_in_progress = False  # 防止并发训练

        self._create_ui()

    def _create_ui(self):
        """创建主界面"""

        # 顶部导航栏
        navbar = ctk.CTkFrame(self.root, fg_color="#FFFFFF", height=60, corner_radius=0)
        navbar.pack(fill=tk.X, side=tk.TOP)
        navbar.pack_propagate(False)

        ctk.CTkLabel(navbar, text="ML Model Lab",
                    font=ctk.CTkFont("Microsoft YaHei", size=20, weight="bold"),
                    text_color=COLORS['title']).pack(side=tk.LEFT, padx=20)

        ctk.CTkFrame(navbar, fg_color="#E5E7EB", width=2, height=30).pack(side=tk.LEFT, padx=10)

        ctk.CTkButton(navbar, text="上传数据", width=100, height=36,
                      fg_color=COLORS['primary'], hover_color="#005BB7",
                      font=ctk.CTkFont("Microsoft YaHei", size=12, weight="bold"),
                      corner_radius=8, command=self._upload_data).pack(side=tk.LEFT, padx=8, pady=12)

        ctk.CTkButton(navbar, text="预览数据", width=90, height=36,
                      fg_color="#F3F4F6", hover_color="#E5E7EB", text_color=COLORS['text'],
                      font=ctk.CTkFont("Microsoft YaHei", size=11),
                      corner_radius=8, command=self._preview_data).pack(side=tk.LEFT, padx=4, pady=12)

        ctk.CTkButton(navbar, text="加载模型", width=90, height=36,
                      fg_color="#F3F4F6", hover_color="#E5E7EB", text_color=COLORS['text'],
                      font=ctk.CTkFont("Microsoft YaHei", size=11),
                      corner_radius=8, command=self._load_model).pack(side=tk.LEFT, padx=4, pady=12)

        self.inference_btn = ctk.CTkButton(navbar, text="模型推理", width=90, height=36,
                                            fg_color="#F3F4F6", hover_color="#E5E7EB",
                                            text_color=COLORS['hint'],
                                            font=ctk.CTkFont("Microsoft YaHei", size=11),
                                            corner_radius=8, command=self._show_inference,
                                            state="disabled")
        self.inference_btn.pack(side=tk.LEFT, padx=4, pady=12)

        ctk.CTkButton(navbar, text="保存模型", width=90, height=36,
                      fg_color="#F3F4F6", hover_color="#E5E7EB", text_color=COLORS['text'],
                      font=ctk.CTkFont("Microsoft YaHei", size=11),
                      corner_radius=8, command=self._save_model).pack(side=tk.LEFT, padx=4, pady=12)

        self.status_label = ctk.CTkLabel(navbar, text="未加载数据",
                                         font=ctk.CTkFont("Microsoft YaHei", size=13, weight="bold"),
                                         text_color=COLORS['hint'])
        self.status_label.pack(side=tk.RIGHT, padx=20)

        # 主内容区 - 4:6 黄金非对称布局
        main = ctk.CTkFrame(self.root, fg_color="#F0F2F5")
        main.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)  # 统一外边距20px

        # 将主容器划分为10个等宽列单位
        main.grid_columnconfigure(0, weight=4)   # 左侧特征选择池占4单位 (40%)
        main.grid_columnconfigure(1, weight=6)   # 右侧算法实验层占6单位 (60%)
        main.grid_rowconfigure(0, weight=1)

        # 两卡片之间保持20px间距
        self._create_left_panel(main).grid(row=0, column=0, sticky="nsew", padx=(0, 20))
        self._create_right_panel(main).grid(row=0, column=1, sticky="nsew")

    def _create_left_panel(self, parent):
        """左侧面板（特征选择池）- 静态数据管理层，40%宽度"""
        panel = ctk.CTkFrame(parent, fg_color="#FFFFFF", corner_radius=12)

        # 特征选择池
        feature = ctk.CTkFrame(panel, fg_color="#FFFFFF")
        feature.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)  # 统一内边距20px

        ctk.CTkLabel(feature, text="特征选择池",
                    font=ctk.CTkFont("Microsoft YaHei", size=18, weight="bold"),
                    text_color=COLORS['title']).pack(anchor=tk.W, padx=10, pady=(10, 6))

        # 表头行：特征名称 + X + Y（右侧预留滚动条宽度）
        header_row = ctk.CTkFrame(feature, fg_color="transparent")
        header_row.pack(fill=tk.X, padx=(10, 46), pady=(0, 4))  # 右侧46px补偿滚动条+偏移

        ctk.CTkLabel(header_row, text="特征名称",
                    font=ctk.CTkFont("Microsoft YaHei", size=13, weight="bold"),
                    text_color=COLORS['title'], anchor="w", width=200
        ).pack(side=tk.LEFT, padx=(8, 0))

        header_right = ctk.CTkFrame(header_row, fg_color="transparent")
        header_right.pack(side=tk.RIGHT)

        ctk.CTkLabel(header_right, text="X",
                    font=ctk.CTkFont("Microsoft YaHei", size=13, weight="bold"),
                    text_color=COLORS['title'], width=20, anchor="center"
        ).pack(side=tk.LEFT, padx=(0, 8))

        ctk.CTkLabel(header_right, text="Y",
                    font=ctk.CTkFont("Microsoft YaHei", size=13, weight="bold"),
                    text_color=COLORS['title'], width=20, anchor="center"
        ).pack(side=tk.LEFT)

        self.feature_list = ctk.CTkScrollableFrame(feature, fg_color="#F9FAFB", corner_radius=6)
        self.feature_list.pack(fill=tk.BOTH, expand=True, padx=10, pady=8)

        self.output_status = ctk.CTkLabel(feature, text="已选择: 0个输入, 0个输出",
                                          font=ctk.CTkFont("Microsoft YaHei", size=12, weight="bold"),
                                          text_color=COLORS['text'])
        self.output_status.pack(anchor=tk.W, padx=10, pady=(6, 12))

        return panel

    def _create_right_panel(self, parent):
        """右侧面板（算法配置 + 性能看板）- 动态算法实验层，60%宽度，预留扩展空间"""
        panel = ctk.CTkFrame(parent, fg_color="#FFFFFF", corner_radius=12)

        # 三行布局：配置区(填充) → 训练控制(固定) → 性能看板(贴底)
        panel.grid_rowconfigure(0, weight=1)  # 配置区填充全部剩余空间
        panel.grid_columnconfigure(0, weight=1)

        # ===== 上部分：算法配置区（紧贴训练控制栏） =====
        top_frame = ctk.CTkFrame(panel, fg_color="#FFFFFF")
        top_frame.grid(row=0, column=0, sticky="nsew", padx=20, pady=(20, 0))

        # 算法选择（下拉框 + 时间序列开关同行）
        ctk.CTkLabel(top_frame, text="算法选择",
                    font=ctk.CTkFont("Microsoft YaHei", size=15, weight="bold"),
                    text_color=COLORS['title']).pack(anchor=tk.W, pady=(0, 8))

        algo_row = ctk.CTkFrame(top_frame, fg_color="transparent")
        algo_row.pack(fill=tk.X, pady=(0, 12))

        self.algo_menu = ctk.CTkOptionMenu(algo_row, values=sorted(ALGO_CONFIG.keys()),
                                           font=ctk.CTkFont("Microsoft YaHei", size=12),
                                           width=160, height=34, corner_radius=8,
                                           fg_color=COLORS['primary'], button_color="#005BB7",
                                           dropdown_fg_color="#FFFFFF",
                                           command=self._on_algo_change)
        self.algo_menu.set(self.current_algo)
        self.algo_menu.pack(side=tk.LEFT)

        # 训练中参数锁定提示条（初始隐藏）
        self.lock_notice = ctk.CTkLabel(
            top_frame,
            text="⏳ 模型训练中，所有参数已锁定不可修改",
            font=ctk.CTkFont("Microsoft YaHei", size=12, weight="bold"),
            text_color="#FFFFFF",
            fg_color=COLORS['warning'],
            corner_radius=6,
        )

        self.ts_toggle_var = tk.BooleanVar(value=False)
        self.ts_toggle = ctk.CTkSwitch(
            algo_row, text="时间序列预测模式",
            variable=self.ts_toggle_var,
            command=self._on_ts_toggle,
            font=ctk.CTkFont("Microsoft YaHei", size=12, weight="bold"),
            progress_color=COLORS['primary'],
        )
        self.ts_toggle.pack(side=tk.LEFT, padx=16)

        # 参数配置区（填充剩余空间，紧贴训练控制栏）
        param_card = ctk.CTkFrame(top_frame, fg_color=COLORS['card_bg'], corner_radius=8)
        param_card.pack(fill=tk.BOTH, expand=True, pady=(0, 0))

        ctk.CTkLabel(param_card, text="参数配置",
                    font=ctk.CTkFont("Microsoft YaHei", size=14, weight="bold"),
                    text_color=COLORS['title']).pack(anchor=tk.W, padx=12, pady=(12, 6))

        self.param_container = ctk.CTkScrollableFrame(param_card, fg_color="transparent")
        self.param_container.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 12))

        # TS 参数控件引用（由 _render_params 动态创建/销毁）
        self.ts_date_dropdown = None
        self.ts_lag_slider = None
        self.ts_lag_label = None
        self.ts_fh_slider = None
        self.ts_fh_label = None
        self.ts_freq_dropdown = None

        self._render_params(self.current_algo)

        # ===== 训练控制栏（独立一行，紧贴配置区和性能看板） =====
        ctrl_bar = ctk.CTkFrame(panel, fg_color="#FFFFFF", height=56)
        ctrl_bar.grid(row=1, column=0, sticky="ew", padx=20, pady=(0, 0))
        ctrl_bar.pack_propagate(False)

        ctrl_inner = ctk.CTkFrame(ctrl_bar, fg_color="transparent")
        ctrl_inner.pack(fill=tk.X, padx=4, pady=8)

        ctk.CTkLabel(ctrl_inner, text="测试集:",
                    font=ctk.CTkFont("Microsoft YaHei", size=12, weight="bold"),
                    text_color=COLORS['title']).pack(side=tk.LEFT)

        self.test_ratio = ctk.CTkOptionMenu(ctrl_inner, values=["0.1", "0.2", "0.3"],
                                            width=80, height=28, corner_radius=6,
                                            fg_color="#E5E7EB", button_color="#D1D5DB",
                                            text_color=COLORS['text'])
        self.test_ratio.pack(side=tk.LEFT, padx=8)

        self.shuffle_var = tk.BooleanVar(value=True)
        self.shuffle_cb = ctk.CTkCheckBox(
            ctrl_inner, text="打乱数据", variable=self.shuffle_var,
            width=20, checkbox_width=16, checkbox_height=16,
            fg_color=COLORS['primary'], hover_color="#005BB7",
            border_color="#D1D5DB", corner_radius=3,
            font=ctk.CTkFont("Microsoft YaHei", size=11),
        )
        self.shuffle_cb.pack(side=tk.LEFT, padx=8)

        self.progress = ctk.CTkProgressBar(ctrl_bar, height=3, corner_radius=2,
                                           fg_color="#E5E7EB", progress_color=COLORS['primary'])
        self.progress.pack(fill=tk.X, side=tk.BOTTOM)
        self.progress.set(0)

        self.cancel_btn = ctk.CTkButton(ctrl_inner, text="取消", width=80, height=36,
                                        fg_color="#EF4444", hover_color="#DC2626",
                                        font=ctk.CTkFont("Microsoft YaHei", size=13, weight="bold"),
                                        corner_radius=10, command=self._cancel_training)
        self.cancel_btn.pack(side=tk.RIGHT, padx=(0, 8))
        self.cancel_btn.pack_forget()

        self.train_btn = ctk.CTkButton(ctrl_inner, text="开始训练", width=140, height=36,
                                       fg_color=COLORS['primary'], hover_color="#005BB7",
                                       font=ctk.CTkFont("Microsoft YaHei", size=13, weight="bold"),
                                       corner_radius=10, command=self._start_training)
        self.train_btn.pack(side=tk.RIGHT)

        # ===== 下部分：性能看板区（贴底） =====
        bottom_frame = ctk.CTkFrame(panel, fg_color="#FFFFFF")
        bottom_frame.grid(row=2, column=0, sticky="nsew", padx=20, pady=(0, 20))

        title_row = ctk.CTkFrame(bottom_frame, fg_color="transparent")
        title_row.pack(fill=tk.X, pady=(0, 10))

        ctk.CTkLabel(title_row, text="性能看板",
                    font=ctk.CTkFont("Microsoft YaHei", size=16, weight="bold"),
                    text_color=COLORS['title']).pack(side=tk.LEFT)

        self.algo_tag = ctk.CTkLabel(title_row, text="",
                                      font=ctk.CTkFont("Microsoft YaHei", size=14, weight="bold"),
                                      text_color=COLORS['hint'])
        self.algo_tag.pack(side=tk.LEFT, padx=12)

        # 指标卡片行
        cards_frame = ctk.CTkFrame(bottom_frame, fg_color="transparent")
        cards_frame.pack(fill=tk.X, pady=(0, 4))

        self.r2_card = ModernMetricsCard(cards_frame, "R²", metric_type="r2")
        self.r2_card.pack(side=tk.LEFT, padx=(0, 10), fill=tk.X, expand=True)

        self.mae_card = ModernMetricsCard(cards_frame, "MAE")
        self.mae_card.pack(side=tk.LEFT, padx=10, fill=tk.X, expand=True)

        self.rmse_card = ModernMetricsCard(cards_frame, "RMSE")
        self.rmse_card.pack(side=tk.LEFT, padx=(10, 0), fill=tk.X, expand=True)

        # 时间序列指标卡片行（独立一行，初始隐藏，避免单行5卡片压缩）
        self.ts_cards_frame = ctk.CTkFrame(bottom_frame, fg_color="transparent")

        self.mape_card = ModernMetricsCard(self.ts_cards_frame, "MAPE (%)")
        self.mape_card.pack(side=tk.LEFT, padx=(0, 10), fill=tk.X, expand=True)

        self.smape_card = ModernMetricsCard(self.ts_cards_frame, "SMAPE (%)")
        self.smape_card.pack(side=tk.LEFT, padx=(10, 0), fill=tk.X, expand=True)

        # 说明文字
        ctk.CTkLabel(bottom_frame, text="训练完成后，指标将自动更新",
                    font=ctk.CTkFont("Microsoft YaHei", size=12),
                    text_color=COLORS['hint']).pack(anchor=tk.W)

        return panel

    def _render_params(self, algo):
        """动态渲染参数配置（含全局迭代次数、神经网络动态层数、时间序列参数）"""
        for w in self.param_container.winfo_children():
            w.destroy()

        self.param_widgets = {}

        # ===== 全局迭代参数（统一UI） =====
        iter_config = GLOBAL_ITER_MAPPING.get(algo)
        if iter_config:
            iter_row = ctk.CTkFrame(self.param_container, fg_color="transparent")
            iter_row.pack(fill=tk.X, pady=(3, 8))

            ctk.CTkLabel(iter_row, text=iter_config['label'], width=80, anchor="w",
                        font=ctk.CTkFont("Microsoft YaHei", size=12, weight="bold"),
                        text_color=COLORS['title']).pack(side=tk.LEFT)

            iter_slider = ctk.CTkSlider(iter_row, from_=50, to=500,
                                        width=100, height=20, corner_radius=5,
                                        fg_color="#E5E7EB", progress_color=COLORS['primary'],
                                        button_color=COLORS['primary'])
            iter_slider.set(200)

            iter_val_label = ctk.CTkLabel(iter_row, text="200", width=40,
                                          font=ctk.CTkFont("Microsoft YaHei", size=12))
            iter_slider.configure(command=lambda v, l=iter_val_label: l.configure(text=str(int(v))))
            iter_val_label.pack(side=tk.LEFT, padx=4)

            iter_slider.pack(side=tk.LEFT, padx=8)
            self.param_widgets['_global_iter'] = iter_slider
            self.param_widgets['_global_iter_param'] = iter_config['param']
        else:
            # 无迭代参数的模型显示提示
            iter_row = ctk.CTkFrame(self.param_container, fg_color="transparent")
            iter_row.pack(fill=tk.X, pady=(3, 8))

            ctk.CTkLabel(iter_row, text="迭代次数", width=80, anchor="w",
                        font=ctk.CTkFont("Microsoft YaHei", size=12, weight="bold"),
                        text_color=COLORS['title']).pack(side=tk.LEFT)

            ctk.CTkLabel(iter_row, text="此模型无迭代参数",
                        font=ctk.CTkFont("Microsoft YaHei", size=12),
                        text_color=COLORS['hint']).pack(side=tk.LEFT, padx=8)

        # ===== 神经网络特殊处理：层数 + 动态神经元输入 =====
        algo_config = ALGO_CONFIG.get(algo, {})
        if algo_config.get('is_neural_network'):
            default_layers = algo_config.get('default_layers', 2)
            default_neurons = algo_config.get('default_neurons', [100, 50])

            # 层数滑块
            layer_row = ctk.CTkFrame(self.param_container, fg_color="transparent")
            layer_row.pack(fill=tk.X, pady=(6, 4))

            ctk.CTkLabel(layer_row, text="隐藏层数", width=80, anchor="w",
                        font=ctk.CTkFont("Microsoft YaHei", size=12, weight="bold"),
                        text_color=COLORS['title']).pack(side=tk.LEFT)

            layer_slider = ctk.CTkSlider(layer_row, from_=1, to=6,
                                        width=100, height=20, corner_radius=5,
                                        fg_color="#E5E7EB", progress_color=COLORS['primary'],
                                        button_color=COLORS['primary'])
            layer_slider.set(default_layers)

            layer_val_label = ctk.CTkLabel(layer_row, text=str(default_layers), width=30,
                                           font=ctk.CTkFont("Microsoft YaHei", size=12))
            layer_val_label.pack(side=tk.LEFT, padx=4)
            layer_slider.pack(side=tk.LEFT, padx=8)

            # 神经元输入容器
            self.neuron_container = ctk.CTkFrame(self.param_container, fg_color="transparent")
            self.neuron_container.pack(fill=tk.X, pady=4)

            # 计算压力警告行（仅在确实警告时显示，避免空白占位）
            warning_row = ctk.CTkFrame(self.param_container, fg_color="transparent")

            self.neuron_warning = ctk.CTkLabel(warning_row, text="",
                                              font=ctk.CTkFont("Microsoft YaHei", size=11),
                                              text_color=COLORS['warning'])

            # 神经元输入框列表
            self.neuron_entries = []

            # 创建神经元输入框的函数
            def create_neuron_inputs(n_layers, default_vals=None):
                # 清除现有输入框
                for w in self.neuron_container.winfo_children():
                    w.destroy()
                self.neuron_entries = []

                for i in range(n_layers):
                    row = ctk.CTkFrame(self.neuron_container, fg_color="transparent")
                    row.pack(fill=tk.X, pady=2)

                    # 层标签
                    ctk.CTkLabel(row, text=f"第{i+1}层神经元", width=80, anchor="w",
                                font=ctk.CTkFont("Microsoft YaHei", size=12, weight="bold"),
                                text_color=COLORS['title']).pack(side=tk.LEFT)

                    # 神经元数量输入框
                    default_val = default_vals[i] if default_vals and i < len(default_vals) else 64
                    entry = ctk.CTkEntry(row, width=80, height=24, corner_radius=5,
                                        fg_color="#E5E7EB", border_color="#D1D5DB",
                                        text_color=COLORS['text'])
                    entry.insert(0, str(default_val))
                    entry.pack(side=tk.LEFT, padx=8)
                    self.neuron_entries.append(entry)

                # 初始更新警告
                update_warning()

            # 更新计算压力警告
            def update_warning():
                try:
                    total = sum(int(e.get()) for e in self.neuron_entries if e.get().isdigit())
                    if total > 1000:
                        self.neuron_warning.configure(text=f"计算压力大 (共{total}神经元)")
                        self.neuron_warning.pack(side=tk.LEFT, padx=(88, 0))
                        warning_row.pack(fill=tk.X, pady=(2, 0))  # 有警告时才显示
                    else:
                        self.neuron_warning.configure(text="")
                        self.neuron_warning.pack_forget()
                        warning_row.pack_forget()  # 无警告时隐藏整行
                except:
                    self.neuron_warning.configure(text="")
                    self.neuron_warning.pack_forget()
                    warning_row.pack_forget()

            # 层数变化回调
            def on_layer_change(val):
                layer_val_label.configure(text=str(int(val)))
                n_layers = int(val)
                # 使用默认神经元列表，根据层数截取或补全
                new_defaults = default_neurons[:n_layers] if n_layers <= len(default_neurons) else \
                              default_neurons + [64] * (n_layers - len(default_neurons))
                create_neuron_inputs(n_layers, new_defaults)

            layer_slider.configure(command=on_layer_change)

            # 初始创建神经元输入框
            create_neuron_inputs(default_layers, default_neurons)

            # 绑定神经元输入框变化事件
            for entry in self.neuron_entries:
                entry.bind('<KeyRelease>', lambda e: update_warning())

            self.param_widgets['_layer_slider'] = layer_slider
            self.param_widgets['_neuron_entries'] = self.neuron_entries

        # ===== 算法特有参数（非神经网络） =====
        config = algo_config.get('params', {})

        # 需要显示为浮点数的参数
        float_params = ['learning_rate', 'C', 'epsilon', 'alpha', 'ccp_alpha']

        for name, cfg in config.items():
            row = ctk.CTkFrame(self.param_container, fg_color="transparent")
            row.pack(fill=tk.X, pady=3)

            ctk.CTkLabel(row, text=cfg['label'], width=80, anchor="w",
                        font=ctk.CTkFont("Microsoft YaHei", size=12, weight="bold"),
                        text_color=COLORS['title']).pack(side=tk.LEFT)

            param_type = cfg.get('type', 'dropdown')
            widget = None

            if param_type == 'slider':
                widget = ctk.CTkSlider(row, from_=cfg['min'], to=cfg['max'],
                                       width=100, height=20, corner_radius=5,
                                       fg_color="#E5E7EB", progress_color=COLORS['primary'],
                                       button_color=COLORS['primary'])
                widget.set(cfg['default'])

                if name in float_params:
                    default_text = f"{cfg['default']:.2f}"
                    val_label = ctk.CTkLabel(row, text=default_text, width=40,
                                            font=ctk.CTkFont("Microsoft YaHei", size=12))
                    widget.configure(command=lambda v, l=val_label: l.configure(text=f"{v:.2f}"))
                else:
                    val_label = ctk.CTkLabel(row, text=str(int(cfg['default'])), width=30,
                                            font=ctk.CTkFont("Microsoft YaHei", size=12))
                    widget.configure(command=lambda v, l=val_label: l.configure(text=str(int(v))))
                val_label.pack(side=tk.LEFT, padx=4)

            elif param_type == 'dropdown':
                widget = ctk.CTkOptionMenu(row, values=cfg['options'],
                                           width=100, height=24, corner_radius=5,
                                           fg_color="#E5E7EB", button_color="#D1D5DB",
                                           text_color=COLORS['text'])
                widget.set(cfg['default'])

            elif param_type == 'entry':
                widget = ctk.CTkEntry(row, width=100, height=24, corner_radius=5,
                                      fg_color="#E5E7EB", border_color="#D1D5DB",
                                      text_color=COLORS['text'])
                widget.insert(0, str(cfg['default']))

            if widget:
                widget.pack(side=tk.LEFT, padx=8)
                self.param_widgets[name] = widget

        # ===== 时间序列参数（开关开启时显示在算法参数下方） =====
        if self.is_time_series:
            ts_title = ctk.CTkFrame(self.param_container, fg_color="transparent")
            ts_title.pack(fill=tk.X, pady=(10, 4))

            ctk.CTkLabel(ts_title, text="时间序列参数",
                        font=ctk.CTkFont("Microsoft YaHei", size=12, weight="bold"),
                        text_color=COLORS['primary'],
                        ).pack(side=tk.LEFT)
            ctk.CTkFrame(ts_title, fg_color="#E5E7EB", height=1).pack(
                side=tk.LEFT, fill=tk.X, expand=True, padx=(8, 0))

            date_row = ctk.CTkFrame(self.param_container, fg_color="transparent")
            date_row.pack(fill=tk.X, pady=3)

            ctk.CTkLabel(date_row, text="日期列", width=80, anchor="w",
                        font=ctk.CTkFont("Microsoft YaHei", size=12, weight="bold"),
                        text_color=COLORS['title']).pack(side=tk.LEFT)

            date_cols = []
            if self.data_handler.data is not None:
                date_cols = self.data_handler.get_potential_date_columns()
            date_values = date_cols if date_cols else ["(未检测到日期列)"]
            self.ts_date_dropdown = ctk.CTkOptionMenu(
                date_row, values=date_values,
                width=160, height=28, corner_radius=6,
                fg_color="#E5E7EB", button_color="#D1D5DB",
                text_color=COLORS['text'],
            )
            if date_cols:
                self.ts_date_dropdown.set(date_cols[0])
            self.ts_date_dropdown.pack(side=tk.LEFT, padx=8)

            lag_row = ctk.CTkFrame(self.param_container, fg_color="transparent")
            lag_row.pack(fill=tk.X, pady=3)

            ctk.CTkLabel(lag_row, text="滞后窗口", width=80, anchor="w",
                        font=ctk.CTkFont("Microsoft YaHei", size=12, weight="bold"),
                        text_color=COLORS['title']).pack(side=tk.LEFT)

            self.ts_lag_slider = ctk.CTkSlider(
                lag_row, from_=1, to=30, width=100, height=20, corner_radius=5,
                fg_color="#E5E7EB", progress_color=COLORS['primary'],
                button_color=COLORS['primary'],
            )
            self.ts_lag_slider.set(5)
            self.ts_lag_label = ctk.CTkLabel(lag_row, text="5", width=30,
                                            font=ctk.CTkFont("Microsoft YaHei", size=12))
            self.ts_lag_label.pack(side=tk.LEFT, padx=4)
            self.ts_lag_slider.pack(side=tk.LEFT, padx=8)
            self.ts_lag_slider.configure(
                command=lambda v: self.ts_lag_label.configure(text=str(int(v)))
            )

            fh_row = ctk.CTkFrame(self.param_container, fg_color="transparent")
            fh_row.pack(fill=tk.X, pady=(3, 6))

            ctk.CTkLabel(fh_row, text="预测步长", width=80, anchor="w",
                        font=ctk.CTkFont("Microsoft YaHei", size=12, weight="bold"),
                        text_color=COLORS['title']).pack(side=tk.LEFT)

            self.ts_fh_slider = ctk.CTkSlider(
                fh_row, from_=1, to=20, width=100, height=20, corner_radius=5,
                fg_color="#E5E7EB", progress_color=COLORS['primary'],
                button_color=COLORS['primary'],
            )
            self.ts_fh_slider.set(1)
            self.ts_fh_label = ctk.CTkLabel(fh_row, text="1", width=30,
                                           font=ctk.CTkFont("Microsoft YaHei", size=12))
            self.ts_fh_label.pack(side=tk.LEFT, padx=4)
            self.ts_fh_slider.pack(side=tk.LEFT, padx=8)
            self.ts_fh_slider.configure(
                command=lambda v: self.ts_fh_label.configure(text=str(int(v)))
            )

            # 频率重采样
            freq_row = ctk.CTkFrame(self.param_container, fg_color="transparent")
            freq_row.pack(fill=tk.X, pady=(3, 6))

            ctk.CTkLabel(freq_row, text="日期频率", width=80, anchor="w",
                        font=ctk.CTkFont("Microsoft YaHei", size=12, weight="bold"),
                        text_color=COLORS['title']).pack(side=tk.LEFT)

            freq_options = ['自动推断', '秒 (S)', '分钟 (T)', '小时 (H)', '日 (D)', '工作日 (B)', '月 (M)']
            self.ts_freq_dropdown = ctk.CTkOptionMenu(
                freq_row, values=freq_options,
                width=130, height=28, corner_radius=6,
                fg_color="#E5E7EB", button_color="#D1D5DB",
                text_color=COLORS['text'],
            )
            self.ts_freq_dropdown.set('自动推断')
            self.ts_freq_dropdown.pack(side=tk.LEFT, padx=8)

            ctk.CTkLabel(freq_row, text="填补缺失日期，防滞后错位",
                        font=ctk.CTkFont("Microsoft YaHei", size=10),
                        text_color=COLORS['hint']).pack(side=tk.LEFT, padx=4)

    def _on_algo_change(self, algo):
        self.current_algo = algo
        self._render_params(algo)

    def _on_ts_toggle(self):
        """时间序列模式切换"""
        self.is_time_series = self.ts_toggle_var.get()
        self._render_params(self.current_algo)

    @staticmethod
    def _parse_param_value(val):
        """将 widget 字符串值解析为合适的 Python 类型"""
        if val in ('True', 'False'):
            return val  # 布尔字符串由 model_handler 统一处理
        try:
            return int(val)
        except ValueError:
            try:
                return float(val)
            except ValueError:
                return val

    def _upload_data(self):
        file_path = filedialog.askopenfilename(
            title="选择数据文件",
            filetypes=[("CSV", "*.csv"), ("Excel", "*.xlsx *.xls")]
        )
        if not file_path:
            return

        try:
            self.data_handler.load_file(file_path)
            shape = self.data_handler.get_data_shape()
            self.status_label.configure(text=f"{os.path.basename(file_path)} | {shape[0]}行 {shape[1]}列")
            self._update_features()

            # 更新时间序列日期列下拉框（仅在TS模式开启时控件存在）
            if self.ts_date_dropdown is not None and self.data_handler.data is not None:
                date_cols = self.data_handler.get_potential_date_columns()
                if date_cols:
                    self.ts_date_dropdown.configure(values=date_cols)
                    self.ts_date_dropdown.set(date_cols[0])
        except Exception as e:
            self._show_error(f"加载失败: {e}")

    def _preview_data(self):
        """弹出窗口预览数据 - 使用Treeview表格支持双向滚动和列宽调整"""
        if self.data_handler.data is None:
            self._show_error("请先上传数据！")
            return

        # 创建预览窗口
        preview_win = ctk.CTkToplevel(self.root)
        preview_win.title("数据预览")
        preview_win.geometry("900x500")

        # 标题
        ctk.CTkLabel(preview_win, text=f"数据预览 - 共{self.data_handler.get_data_shape()[0]}行 {self.data_handler.get_data_shape()[1]}列，显示前20行",
                    font=ctk.CTkFont("Microsoft YaHei", size=13, weight="bold"),
                    text_color=COLORS['title']).pack(pady=10)

        # 创建Treeview表格容器
        table_container = ctk.CTkFrame(preview_win, fg_color="#FFFFFF", corner_radius=8)
        table_container.pack(fill=tk.BOTH, expand=True, padx=15, pady=10)

        sample = self.data_handler.get_sample_data(20)
        cols = list(sample.columns)

        # Treeview样式配置
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Preview.Treeview",
                       background="#FFFFFF",
                       fieldbackground="#FFFFFF",
                       foreground=COLORS['text'],
                       rowheight=28)
        style.configure("Preview.Treeview.Heading",
                       background="#E5E7EB",
                       foreground=COLORS['title'],
                       font=('Microsoft YaHei', 10, 'bold'),
                       rowheight=32)
        style.map("Preview.Treeview",
                 background=[('selected', COLORS['selected_input'])])

        # 创建Treeview（支持横向+纵向滚动）
        tree_frame = tk.Frame(table_container)
        tree_frame.pack(fill=tk.BOTH, expand=True)

        # 垂直滚动条
        v_scroll = tk.Scrollbar(tree_frame, orient=tk.VERTICAL)
        v_scroll.pack(side=tk.RIGHT, fill=tk.Y)

        # 水平滚动条
        h_scroll = tk.Scrollbar(tree_frame, orient=tk.HORIZONTAL)
        h_scroll.pack(side=tk.BOTTOM, fill=tk.X)

        # Treeview控件
        tree = ttk.Treeview(tree_frame, columns=cols, show="headings",
                            yscrollcommand=v_scroll.set, xscrollcommand=h_scroll.set,
                            style="Preview.Treeview", height=20)

        # 计算初始列宽（基于列名长度和内容长度）
        def calc_column_width(col_name, data_series):
            """智能计算列宽：取列名长度和数据最大长度"""
            name_len = len(col_name)
            # 取前5行数据的最大长度作为参考
            sample_vals = data_series.head(5).astype(str)
            max_val_len = max(len(str(v)) for v in sample_vals) if len(sample_vals) > 0 else 10
            # 列宽 = max(列名长度, 数据最大长度) * 字符宽度 + padding
            char_width = 10  # 中文字符约10像素
            padding = 20
            optimal_width = max(name_len, max_val_len) * char_width + padding
            # 限制范围：最小50，最大300
            return min(max(optimal_width, 50), 300)

        # 配置列标题和列宽（stretch=False防止自动挤压）
        for col in cols:
            tree.heading(col, text=col)
            # 根据内容智能计算初始宽度
            init_width = calc_column_width(col, sample[col])
            tree.column(col, width=init_width, minwidth=50, stretch=False, anchor=tk.CENTER)

        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # 连接滚动条
        v_scroll.config(command=tree.yview)
        h_scroll.config(command=tree.xview)

        # 填充数据（完整显示）
        for _, row in sample.iterrows():
            values = [str(row[col]) for col in cols]
            tree.insert("", tk.END, values=values)

        # 关闭按钮
        ctk.CTkButton(preview_win, text="关闭", width=80, height=30,
                      fg_color=COLORS['primary'], hover_color="#005BB7",
                      command=preview_win.destroy).pack(pady=10)

    def _update_features(self):
        for w in self.feature_list.winfo_children():
            w.destroy()

        self.feature_rows = {}
        self.input_features = []
        self.output_features = []

        for feat in self.data_handler.get_features():
            row = FeatureRow(self.feature_list, feat, self._on_feature_change)
            row.pack(fill=tk.X, pady=1)
            self.feature_rows[feat] = row

        self._update_status()

    def _on_feature_change(self):
        self.input_features = [f for f, r in self.feature_rows.items() if r.get_state()['input']]
        self.output_features = [f for f, r in self.feature_rows.items() if r.get_state()['output']]
        self._update_status()

    def _update_status(self):
        self.output_status.configure(text=f"已选择: {len(self.input_features)}个输入, {len(self.output_features)}个输出")

    def _start_training(self):
        if self._training_in_progress:
            return
        if self.data_handler.data is None:
            self._show_error("请先上传数据！")
            return
        if not self.input_features:
            self._show_error("请选择输入特征！")
            return
        if not self.output_features:
            self._show_error("请选择输出目标！")
            return

        self._training_in_progress = True
        self._lock_ui(True)

        self.status_label.configure(
            text="⏳ 训练中，参数已锁定不可修改...",
            text_color=COLORS['warning'],
        )
        self.cancel_btn.pack(side=tk.RIGHT, padx=(0, 8))
        self.cancel_btn.configure(state="normal")
        self.progress.set(0.1)
        threading.Thread(target=self._train_thread, daemon=True).start()

    def _lock_ui(self, lock):
        """训练时锁定/解锁全部参数控件"""
        state = "disabled" if lock else "normal"
        fg = "#9CA3AF" if lock else COLORS['primary']

        # 训练中提示横幅（显示在算法选择行下方）
        if lock:
            self.lock_notice.pack(fill=tk.X, pady=(0, 8))
        else:
            self.lock_notice.pack_forget()

        self.algo_menu.configure(state=state)
        self.ts_toggle.configure(state=state)
        self.test_ratio.configure(state=state)
        self.shuffle_cb.configure(state=state)
        self.train_btn.configure(
            text="训练中..." if lock else "开始训练",
            state=state,
            fg_color=fg,
            hover_color="#005BB7" if not lock else "#9CA3AF",
        )

        # 锁定/解锁所有参数控件
        for name, w in self.param_widgets.items():
            try:
                w.configure(state=state)
            except Exception:
                pass

        # 锁定特征勾选框
        for row in self.feature_rows.values():
            try:
                row.input_cb.configure(state=state)
                row.output_cb.configure(state=state)
            except Exception:
                pass

        # 锁定导航栏按钮
        for btn in [self.inference_btn]:
            try:
                btn.configure(state=state if not lock else "disabled")
            except Exception:
                pass

    def _cancel_training(self):
        """取消训练（不立即解锁UI，等待训练线程退出后由 _reset 恢复）"""
        self.model_handler.cancel_training()
        self.cancel_btn.configure(state="disabled")
        self.status_label.configure(
            text="⏳ 正在取消训练...",
            text_color=COLORS['warning'],
        )

    def _train_thread(self):
        try:
            # 收集参数
            params = {}

            # 处理全局迭代参数
            if '_global_iter' in self.param_widgets and '_global_iter_param' in self.param_widgets:
                iter_value = int(self.param_widgets['_global_iter'].get())
                iter_param_name = self.param_widgets['_global_iter_param']
                params[iter_param_name] = iter_value

            # 处理神经网络动态层数配置
            if '_neuron_entries' in self.param_widgets:
                neuron_values = []
                for entry in self.param_widgets['_neuron_entries']:
                    try:
                        raw = entry.get().strip()
                        # 移除空白和非法字符，取第一个有效数字
                        import re as _re
                        nums = _re.findall(r'\d+', raw)
                        val = int(nums[0]) if nums else 64
                        if val < 1:
                            val = 64
                        neuron_values.append(val)
                    except Exception:
                        neuron_values.append(64)
                params['hidden_layers'] = ','.join(str(v) for v in neuron_values)

            algo_cfg = ALGO_CONFIG.get(self.current_algo, {}).get('params', {})
            for name, w in self.param_widgets.items():
                if name.startswith('_'):
                    continue

                val = w.get()
                param_cfg = algo_cfg.get(name, {})
                param_type = param_cfg.get('type', '')
                default_val = param_cfg.get('default')

                if param_type == 'slider':
                    # 根据默认值类型判断 int 还是 float
                    if isinstance(default_val, int):
                        params[name] = int(val)
                    else:
                        params[name] = float(val)
                elif param_type == 'dropdown':
                    # 尝试解析为数字，失败则保留字符串
                    params[name] = self._parse_param_value(val)
                elif param_type == 'entry':
                    params[name] = val
                else:
                    # 未知类型：保持原样，由 model_handler 处理
                    params[name] = val

            self.root.after(0, lambda: self.progress.set(0.3))

            if self.is_time_series and self.data_handler.data is not None:
                # ─── 时间序列路径 ───
                from time_series import (generate_lag_features,
                                         TimeSeriesConfig, recursive_predict)

                date_col = self.ts_date_dropdown.get()
                if date_col == "(未检测到日期列)":
                    date_col = ""
                lag_window = int(self.ts_lag_slider.get())
                forecast_horizon = int(self.ts_fh_slider.get())

                # 协变量检查：输入≠输出时，多步递归预测会因 vstack 维度
                # 不匹配而崩溃（预测值回填窗口时列数不一致）
                self._has_external_vars = (
                    self.input_features != self.output_features
                )
                if self._has_external_vars and forecast_horizon > 1:
                    self.root.after(0, lambda: self._show_info(
                        "检测到外部特征（输入与输出特征不一致）。\n"
                        "包含外部变量时无法进行多步自回归递归，"
                        "预测步长已强制降级为 1。"
                    ))
                    forecast_horizon = 1
                    self.root.after(0, lambda: self.ts_fh_slider.set(1))

                # 读取频率参数
                freq = ""
                if self.ts_freq_dropdown is not None:
                    freq = self.ts_freq_dropdown.get()
                    if freq == '自动推断':
                        freq = 'auto'

                ts_cfg = TimeSeriesConfig(
                    enabled=True,
                    date_column=date_col,
                    lag_window=lag_window,
                    forecast_horizon=forecast_horizon,
                    n_input_features_original=len(self.input_features),
                    n_output_features_original=len(self.output_features),
                    freq=freq if freq != 'auto' else '',
                )

                X_ts, y_ts, ts_feature_names, ts_label_names, _last_win = \
                    generate_lag_features(
                        self.data_handler.data,
                        self.input_features,
                        self.output_features,
                        lag_window,
                        forecast_horizon,
                        date_col,
                        freq,
                    )

                n = len(X_ts)
                split_idx = int(n * (1 - float(self.test_ratio.get())))
                X_train, X_test = X_ts[:split_idx], X_ts[split_idx:]
                y_train, y_test = y_ts[:split_idx], y_ts[split_idx:]

                self.root.after(0, lambda: self.progress.set(0.5))

                self.model_handler.time_series_config = ts_cfg.to_dict()
                self.model_handler.create_model(self.current_algo, params)
                train_result = self.model_handler.train(X_train, y_train)

                self.root.after(0, lambda: self.progress.set(0.7))

                y_pred = self.model_handler.predict(X_test)
                self.metrics = self.model_handler.evaluate(
                    y_test, y_pred, include_time_series_metrics=True
                )

                # 保存重采样后的最后 lag_window 行用于推理
                self._ts_last_window = _last_win

            else:
                # ─── 标准（非时间序列）路径 ───
                self.root.after(0, lambda: self.progress.set(0.5))

                X_train, X_test, y_train, y_test = self.data_handler.prepare_train_data(
                    self.input_features, self.output_features,
                    float(self.test_ratio.get()),
                    shuffle=self.shuffle_var.get(),
                )

                self.root.after(0, lambda: self.progress.set(0.7))

                self.model_handler.time_series_config = None
                self.model_handler.create_model(self.current_algo, params)
                train_result = self.model_handler.train(X_train, y_train)
                y_pred = self.model_handler.predict(X_test)
                self.metrics = self.model_handler.evaluate(y_test, y_pred)

            # 检查收敛警告
            convergence_warning = train_result.get('convergence_warning')
            if convergence_warning:
                self._convergence_warning = convergence_warning
            else:
                self._convergence_warning = None

            self.root.after(0, lambda: self._finish(y_test, y_pred))

        except TrainingCancelled:
            self.root.after(0, lambda: self.progress.set(0))
            self.root.after(0, self._reset)
            self.root.after(0, self._clear_training_flag)
        except Exception as e:
            import traceback
            traceback.print_exc()
            error_msg = str(e)
            if "ImportError" in error_msg:
                error_msg = f"依赖缺失: {error_msg}\n请安装相关库"
            self.root.after(0, lambda: self._show_error(f"训练失败: {error_msg}"))
            self.root.after(0, self._reset)
            self.root.after(0, self._clear_training_flag)

    def _finish(self, y_true, y_pred):
        self.progress.set(1.0)

        # 显示当前训练所用的算法
        tag = self.model_handler.model_name
        type_str = "分类" if self.model_handler.is_classification else "回归"
        ts_str = " · 时间序列" if getattr(self.model_handler, 'time_series_config', None) else ""
        self.algo_tag.configure(text=f"({tag} · {type_str}{ts_str})",
                                text_color=COLORS['primary'])

        is_clf = self.model_handler.is_classification
        if is_clf:
            self.mae_card.set_title("Accuracy")
            self.rmse_card.set_title("--")
        else:
            self.mae_card.set_title("MAE")
            self.rmse_card.set_title("RMSE")
        self.r2_card.set_value(self.metrics['R2'])
        if is_clf:
            self.mae_card.set_value(self.metrics.get('Accuracy', 0))
            self.rmse_card.set_value(0)
        else:
            self.mae_card.set_value(self.metrics['MAE'])
            self.rmse_card.set_value(self.metrics['RMSE'])

        # 时间序列指标卡片（独立一行，避免压缩主卡片）
        has_ts = 'MAPE' in self.metrics or 'SMAPE' in self.metrics
        if 'MAPE' in self.metrics:
            self.mape_card.set_value(self.metrics['MAPE'])
        if 'SMAPE' in self.metrics:
            self.smape_card.set_value(self.metrics['SMAPE'])

        if has_ts:
            self.ts_cards_frame.pack(fill=tk.X, pady=(0, 10))
        else:
            self.ts_cards_frame.pack_forget()

        self._reset()

        # 训练完成后启用推理按钮
        self.inference_btn.configure(
            state="normal", fg_color=COLORS['success'],
            hover_color="#059669", text_color="#FFFFFF"
        )

        # 显示训练结果
        if is_clf:
            acc = self.metrics.get('Accuracy', 0)
            result_msg = f"训练完成！\nAccuracy = {acc:.4f}\nR² = {self.metrics['R2']:.4f}"
        else:
            result_msg = f"训练完成！\nR² = {self.metrics['R2']:.4f}"
        if hasattr(self, '_convergence_warning') and self._convergence_warning:
            result_msg += f"\n\n⚠️ 收敛警告:\n{self._convergence_warning}\n建议增加迭代次数或检查特征缩放"
        self._show_info(result_msg)
        self._training_in_progress = False

    def _reset(self):
        self._ts_last_window = None
        self.ts_cards_frame.pack_forget()

        self._lock_ui(False)

        self.cancel_btn.pack_forget()
        if self.data_handler.data is None:
            self.status_label.configure(text="未加载数据", text_color=COLORS['hint'])
        else:
            shape = self.data_handler.get_data_shape()
            self.status_label.configure(
                text=f"{os.path.basename(self.file_path) if self.file_path else '数据'} | {shape[0]}行 {shape[1]}列",
                text_color=COLORS['hint']
            )

    def _clear_training_flag(self):
        """清除训练进行标志（在 _reset 之后由 after 回调）"""
        self._training_in_progress = False

    def _save_model(self):
        if not self.model_handler.is_trained:
            self._show_error("模型未训练！")
            return
        path = filedialog.asksaveasfilename(title="保存模型", defaultextension=".pkl", filetypes=[("模型", "*.pkl")])
        if path and self.model_handler.save_model(path, self.input_features, self.output_features):
            self._show_info("模型已保存！")

    def _load_model(self):
        path = filedialog.askopenfilename(title="加载模型", filetypes=[("模型", "*.pkl")])
        if not path:
            return
        if self.model_handler.load_model(path):
            mh = self.model_handler
            type_str = "分类" if mh.is_classification else "回归"
            mo_str = "多输出" if mh.is_multioutput else ""
            self.status_label.configure(
                text=f"已加载: {mh.model_name} ({type_str}{'/' + mo_str if mo_str else ''}) | "
                     f"输入{mh.input_features and len(mh.input_features) or 0}个 "
                     f"输出{mh.output_features and len(mh.output_features) or 0}个",
                text_color=COLORS['success']
            )
            if mh.input_features:
                self.input_features = list(mh.input_features)
                self.output_features = list(mh.output_features)
            self.inference_btn.configure(
                state="normal", fg_color=COLORS['success'],
                hover_color="#059669", text_color="#FFFFFF"
            )
            self._show_info(
                f"模型已加载！\n名称: {mh.model_name}\n"
                f"类型: {type_str}\n"
                f"输入特征: {len(mh.input_features)}个\n"
                f"输出特征: {len(mh.output_features)}个"
            )

    def _show_inference(self):
        """打开模型推理对话框"""
        if not self.model_handler.is_trained:
            self._show_error("请先训练或加载模型！")
            return

        mh = self.model_handler
        input_feats = mh.input_features if mh.input_features else self.input_features
        output_feats = mh.output_features if mh.output_features else self.output_features

        if not input_feats:
            self._show_error("未找到输入特征名。请确保模型保存时包含了特征信息，或先加载数据并选择特征。")
            return

        # 时间序列推理分支
        ts_cfg = getattr(mh, 'time_series_config', None)
        if ts_cfg and ts_cfg.get('enabled'):
            self._do_ts_inference(mh, ts_cfg)
            return

        self._do_inference(input_feats, output_feats)

    def _do_inference(self, input_feats, output_feats):
        """模型推理对话框 — 卡片式输入参数区 + 滚动式逐行预测结果
        窗口尺寸与右侧算法选择面板一致（约 600px 宽）
        """
        mh = self.model_handler

        type_str = "分类" if mh.is_classification else "回归"

        popup = ctk.CTkToplevel(self.root)
        popup.title(f"模型推理 - {mh.model_name}")
        popup.resizable(False, False)
        popup.transient(self.root)
        popup.grab_set()

        n_feats = len(input_feats)
        win_w = 600
        # 输入卡滚动区：最多 4 行（8 个特征），超出滚动
        input_scroll_h = min(220, ((n_feats + 1) // 2) * 52 + 6)
        # 结果卡滚动区高度：增大以便查看多个输出
        result_scroll_h = 180
        win_h = 70 + (92 + input_scroll_h + 10) + (52 + result_scroll_h + 16) + 30
        self._center_popup(popup, win_w, max(win_h, 420))

        # ── Title ──
        title_frame = ctk.CTkFrame(popup, fg_color="transparent")
        title_frame.pack(fill=tk.X, padx=24, pady=(18, 10))

        ctk.CTkLabel(title_frame,
                     text=f"▌模型推理 - {mh.model_name} ({type_str})",
                     font=ctk.CTkFont("Microsoft YaHei", size=16, weight="bold"),
                     text_color=COLORS['title']).pack(anchor=tk.W)

        info_text = f"输入 {n_feats} 个特征"
        if output_feats:
            info_text += f"  |  输出 {len(output_feats)} 个目标"
        ctk.CTkLabel(title_frame, text=info_text,
                     font=ctk.CTkFont("Microsoft YaHei", size=11),
                     text_color=COLORS['hint']).pack(anchor=tk.W, pady=(3, 0))

        # 计算训练数据均值作为默认填充值
        means = {}
        if self.data_handler.data is not None:
            for feat in input_feats:
                if feat in self.data_handler.data.columns:
                    try:
                        means[feat] = float(self.data_handler.data[feat].mean())
                    except Exception:
                        means[feat] = None

        # ═══════════════════════════════════════════════
        # 输入参数卡片
        # ═══════════════════════════════════════════════
        input_card = ctk.CTkFrame(popup, fg_color=COLORS['card_bg'], corner_radius=8)
        input_card.pack(fill=tk.X, padx=24, pady=(0, 10))

        ctk.CTkLabel(input_card, text="输入参数",
                     font=ctk.CTkFont("Microsoft YaHei", size=14, weight="bold"),
                     text_color=COLORS['title']).pack(anchor=tk.W, padx=14, pady=(12, 8))

        # 滚动式双列输入网格
        input_scroll = ctk.CTkScrollableFrame(
            input_card, fg_color="transparent", height=input_scroll_h)
        input_scroll.pack(fill=tk.X, padx=14, pady=(0, 0))

        entries = {}
        entry_order = []
        col_width = 230

        for i in range(0, n_feats, 2):
            row_frame = ctk.CTkFrame(input_scroll, fg_color="transparent")
            row_frame.pack(fill=tk.X, pady=3)

            for j in range(2):
                idx = i + j
                if idx >= n_feats:
                    spacer = ctk.CTkFrame(row_frame, fg_color="transparent")
                    spacer.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)
                    break

                feat_name = input_feats[idx]
                cell = ctk.CTkFrame(row_frame, fg_color="transparent")
                cell.pack(side=tk.LEFT, padx=6)

                display = feat_name[:20] + ".." if len(feat_name) > 20 else feat_name
                ctk.CTkLabel(cell, text=display,
                             font=ctk.CTkFont("Microsoft YaHei", size=11, weight="bold"),
                             text_color=COLORS['text'],
                             anchor="w").pack(anchor=tk.W, pady=(0, 3))

                entry = ctk.CTkEntry(cell, width=col_width, height=32, corner_radius=6,
                                     fg_color="#FFFFFF", border_color="#D1D5DB",
                                     text_color=COLORS['text'],
                                     font=ctk.CTkFont("Microsoft YaHei", size=12),
                                     placeholder_text="输入值...")
                entry.pack()

                if feat_name in means and means[feat_name] is not None:
                    entry.insert(0, f"{means[feat_name]:.4f}")

                entries[feat_name] = entry
                entry_order.append(entry)

        # Tab / Enter 键导航
        def _make_tab_handler(cur_idx):
            def handler(event):
                next_idx = (cur_idx + 1) % len(entry_order)
                entry_order[next_idx].focus_set()
                return "break"
            return handler

        for i, ent in enumerate(entry_order):
            ent.bind('<Tab>', _make_tab_handler(i))
            if i == len(entry_order) - 1:
                ent.bind('<Return>', lambda e: on_predict())

        # ── 按钮行：状态（左） + 预测按钮（右） ──
        btn_row = ctk.CTkFrame(input_card, fg_color="transparent")
        btn_row.pack(fill=tk.X, padx=14, pady=(6, 12))

        status_label = ctk.CTkLabel(btn_row, text="",
                                    font=ctk.CTkFont("Microsoft YaHei", size=11, weight="bold"),
                                    text_color=COLORS['hint'])
        status_label.pack(side=tk.LEFT, pady=4)

        predict_btn = ctk.CTkButton(
            btn_row, text="开始预测", width=120, height=34,
            fg_color=COLORS['primary'], hover_color="#005BB7",
            font=ctk.CTkFont("Microsoft YaHei", size=12, weight="bold"),
            corner_radius=8)
        predict_btn.pack(side=tk.RIGHT)

        # ═══════════════════════════════════════════════
        # 预测结果卡片（滚动式，高度增大）
        # ═══════════════════════════════════════════════
        result_card = ctk.CTkFrame(popup, fg_color=COLORS['card_bg'], corner_radius=8)
        result_card.pack(fill=tk.X, padx=24, pady=(0, 16))

        ctk.CTkLabel(result_card, text="预测结果",
                     font=ctk.CTkFont("Microsoft YaHei", size=14, weight="bold"),
                     text_color=COLORS['title']).pack(anchor=tk.W, padx=14, pady=(12, 8))

        # 结果滚动容器
        result_scroll = ctk.CTkScrollableFrame(
            result_card, fg_color="transparent", height=result_scroll_h)
        result_scroll.pack(fill=tk.X, padx=14, pady=(0, 12))

        # 结果占位提示
        result_placeholder = ctk.CTkLabel(
            result_scroll, text="点击「开始预测」查看结果",
            font=ctk.CTkFont("Microsoft YaHei", size=12),
            text_color=COLORS['hint'])
        result_placeholder.pack(pady=20)

        # 结果行列表（预测后动态填充）
        result_rows = []

        # 置信度标签引用
        proba_label_ref = [None]

        def _clear_result_rows():
            for row in result_rows:
                row.destroy()
            result_rows.clear()
            result_placeholder.pack_forget()

        def _build_result_rows(n_outputs, out_names, is_clf):
            """根据实际输出数量动态创建结果行"""
            _clear_result_rows()
            for i in range(n_outputs):
                row_frame = ctk.CTkFrame(result_scroll, fg_color="#FFFFFF",
                                         corner_radius=6)
                row_frame.pack(fill=tk.X, pady=2)

                name = out_names[i] if i < len(out_names) else f"输出{i + 1}"
                display = name[:28] + ".." if len(name) > 28 else name
                name_label = ctk.CTkLabel(row_frame, text=display,
                                          font=ctk.CTkFont("Microsoft YaHei", size=12,
                                                           weight="bold"),
                                          text_color=COLORS['text'])
                name_label.pack(side=tk.LEFT, padx=(14, 0), pady=10)

                value_label = ctk.CTkLabel(row_frame, text="--",
                                           font=ctk.CTkFont("Microsoft YaHei", size=14,
                                                            weight="bold"),
                                           text_color=COLORS['hint'])
                value_label.pack(side=tk.RIGHT, padx=(0, 14), pady=10)

                result_rows.append((row_frame, name_label, value_label))

            if is_clf:
                proba_row = ctk.CTkFrame(result_scroll, fg_color="#FFFFFF",
                                         corner_radius=6)
                proba_row.pack(fill=tk.X, pady=2)
                proba_lbl = ctk.CTkLabel(proba_row, text="",
                                         font=ctk.CTkFont("Microsoft YaHei", size=11),
                                         text_color=COLORS['text'])
                proba_lbl.pack(pady=8)
                proba_label_ref[0] = proba_lbl
            else:
                proba_label_ref[0] = None

        def on_predict():
            try:
                values = []
                for feat_name in input_feats:
                    try:
                        raw = entries[feat_name].get().strip()
                    except Exception:
                        status_label.configure(
                            text=f"无法读取 '{feat_name}'", text_color="#EF4444")
                        return
                    if not raw:
                        status_label.configure(
                            text=f"请填写 '{feat_name}'", text_color="#EF4444")
                        return
                    try:
                        values.append(float(raw))
                    except ValueError:
                        status_label.configure(
                            text=f"'{feat_name}' 不是有效数字", text_color="#EF4444")
                        return

                X_input = np.array([values])
                preds = mh.predict(X_input)

                # 根据实际预测结果确定输出个数
                if preds.ndim == 1:
                    n_actual = 1
                else:
                    n_actual = preds.shape[1]

                # 重建结果行（匹配实际输出个数）
                _build_result_rows(n_actual, output_feats,
                                   is_clf=mh.is_classification)

                status_label.configure(
                    text="预测完成",
                    text_color=COLORS['success'])

                if mh.is_classification:
                    proba = mh.predict_proba(X_input)
                    for i, (_, name_lbl, value_lbl) in enumerate(result_rows):
                        cls_val = int(preds[0]) if preds.ndim == 1 else int(preds[0][i])
                        value_lbl.configure(
                            text=f"{cls_val}",
                            text_color=COLORS['primary'])
                    proba_lbl = proba_label_ref[0]
                    if proba_lbl is not None and proba is not None and proba.shape[0] == 1:
                        proba_lbl.configure(
                            text=f"置信度: {float(np.max(proba)):.4f}")
                else:
                    for i, (_, name_lbl, value_lbl) in enumerate(result_rows):
                        val = (float(preds[0]) if preds.ndim == 1
                               else float(preds[0][i]))
                        value_lbl.configure(
                            text=f"{val:.6f}",
                            text_color=COLORS['primary'])
            except Exception as e:
                status_label.configure(
                    text=f"预测失败: {str(e)[:60]}",
                    text_color="#EF4444")
            finally:
                result_card.update_idletasks()

        predict_btn.configure(command=on_predict)

    def _do_ts_inference(self, mh, ts_cfg):
        """时间序列推理对话框 — Matrix 表格布局 + 固定底部水平结果卡片"""
        from time_series import recursive_predict

        lag_window = ts_cfg['lag_window']
        fh = ts_cfg['forecast_horizon']
        n_in = ts_cfg['n_input_features_original']
        n_out = ts_cfg['n_output_features_original']

        orig_input_feats = (self.input_features[:n_in] if self.input_features
                            else [f"特征{i+1}" for i in range(n_in)])
        output_feats = (self.output_features[:n_out] if self.output_features
                         else [f"目标{i+1}" for i in range(n_out)])

        has_external = n_in != n_out

        # 尝试从保存的窗口自动填充
        auto_window = getattr(self, '_ts_last_window', None)
        has_auto = (auto_window is not None and
                    auto_window.shape[0] >= lag_window and
                    auto_window.shape[1] == n_in)

        # ── Window sizing ──
        col_w = 130  # per feature column
        label_w = 80  # time-label column
        table_w = label_w + n_in * col_w + 40
        win_w = max(520, min(700, table_w + 50))
        self._center_popup(popup := ctk.CTkToplevel(self.root), win_w, 520)
        popup.title(f"时序预测 - {mh.model_name}")
        popup.resizable(False, False)
        popup.transient(self.root)
        popup.grab_set()

        # ── Title ──
        title_frame = ctk.CTkFrame(popup, fg_color="transparent")
        title_frame.pack(fill=tk.X, padx=24, pady=(18, 6))

        mode_tag = "自回归" if not has_external else "外生变量"
        ctk.CTkLabel(title_frame,
                     text=f"▌时序预测 - {mh.model_name} ({mode_tag})",
                     font=ctk.CTkFont("Microsoft YaHei", size=16, weight="bold"),
                     text_color=COLORS['title']).pack(anchor=tk.W)

        subtitle = (f"输入历史 {lag_window} 步，预测未来 {fh} 步"
                    if not has_external else
                    f"输入历史 {lag_window} 步，单步预测")
        ctk.CTkLabel(title_frame, text=subtitle,
                     font=ctk.CTkFont("Microsoft YaHei", size=11),
                     text_color=COLORS['hint']).pack(anchor=tk.W, pady=(3, 0))

        # ── Matrix table (scrollable) ──
        scroll_h = min(260, lag_window * 40 + 36)
        table_scroll = ctk.CTkScrollableFrame(
            popup, fg_color="#F8F9FA", corner_radius=10, height=scroll_h)
        table_scroll.pack(fill=tk.BOTH, expand=True, padx=24, pady=(8, 0))

        # Header row
        header = ctk.CTkFrame(table_scroll, fg_color="transparent")
        header.pack(fill=tk.X, pady=(4, 6), padx=8)

        ctk.CTkLabel(header, text="时间步", width=label_w, anchor="w",
                     font=ctk.CTkFont("Microsoft YaHei", size=12, weight="bold"),
                     text_color=COLORS['title']).pack(side=tk.LEFT, padx=(4, 0))

        for fi, feat_name in enumerate(orig_input_feats):
            display = feat_name[:14] + ".." if len(feat_name) > 14 else feat_name
            ctk.CTkLabel(header, text=display, width=col_w, anchor="w",
                         font=ctk.CTkFont("Microsoft YaHei", size=12, weight="bold"),
                         text_color=COLORS['title']).pack(side=tk.LEFT, padx=(8, 0))

        # Data rows
        entries = {}
        for t in range(lag_window):
            row_frame = ctk.CTkFrame(table_scroll, fg_color="transparent")
            row_frame.pack(fill=tk.X, pady=3, padx=8)

            time_label = "t (最新)" if t == 0 else f"t - {t}"
            time_color = COLORS['primary'] if t == 0 else COLORS['text']
            ctk.CTkLabel(row_frame, text=time_label, width=label_w, anchor="w",
                         font=ctk.CTkFont("Microsoft YaHei", size=12,
                                          weight="bold" if t == 0 else "normal"),
                         text_color=time_color).pack(side=tk.LEFT, padx=(4, 0))

            for fi in range(n_in):
                entry = ctk.CTkEntry(row_frame, width=col_w - 12, height=30,
                                     corner_radius=5,
                                     fg_color="#FFFFFF", border_color="#D1D5DB",
                                     text_color=COLORS['text'],
                                     font=ctk.CTkFont("Microsoft YaHei", size=11))
                entry.pack(side=tk.LEFT, padx=(8, 0))

                if has_auto and t < auto_window.shape[0]:
                    entry.insert(0, f"{auto_window[-(t + 1), fi]:.4f}")

                entries[(t, fi)] = entry

        # ── Fixed bottom panel ──
        bottom = ctk.CTkFrame(popup, fg_color="#FFFFFF", corner_radius=12,
                              border_width=1, border_color="#E5E7EB")
        bottom.pack(side=tk.BOTTOM, fill=tk.X, padx=24, pady=20)

        # Predict button
        btn_text = ("单步预测 (含外部变量)" if has_external
                    else f"预测未来 {fh} 步")
        btn_color = "#E67E22" if has_external else COLORS['primary']
        btn_hover = "#D35400" if has_external else "#005BB7"

        predict_btn = ctk.CTkButton(
            bottom, text=btn_text, width=180, height=36,
            fg_color=btn_color, hover_color=btn_hover,
            font=ctk.CTkFont("Microsoft YaHei", size=13, weight="bold"),
            corner_radius=10)
        predict_btn.pack(pady=(16, 8))

        # Result cards container (always visible)
        result_container = ctk.CTkFrame(bottom, fg_color="transparent")

        result_status = ctk.CTkLabel(result_container, text="等待预测",
                                     font=ctk.CTkFont("Microsoft YaHei", size=11,
                                                      weight="bold"),
                                     text_color=COLORS['hint'])
        result_status.pack(pady=(4, 8))

        # Horizontal mini-cards for each forecast step
        cards_frame = ctk.CTkFrame(result_container, fg_color="transparent")
        cards_frame.pack(pady=(0, 4))

        # Placeholder cards (shown before prediction, ModernMetricsCard style)
        placeholder_cards = []
        num_cards = 1 if has_external else fh
        for step in range(num_cards):
            card = ctk.CTkFrame(cards_frame, fg_color="#FFFFFF", corner_radius=8,
                                border_width=1, border_color="#E5E7EB",
                                width=110, height=68)
            card.pack(side=tk.LEFT, padx=8, pady=(0, 8))
            card.pack_propagate(False)

            step_label = "t+1" if has_external else f"t+{step + 1}"
            ctk.CTkLabel(card, text=step_label,
                         font=ctk.CTkFont("Microsoft YaHei", size=11),
                         text_color=COLORS['hint']).pack(pady=(8, 0))
            ctk.CTkLabel(card, text="--",
                         font=ctk.CTkFont("Microsoft YaHei", size=16, weight="bold"),
                         text_color=COLORS['hint']).pack(pady=(0, 8))

            placeholder_cards.append(card)

        def on_forecast():
            try:
                window = np.zeros((lag_window, n_in))
                for t in range(lag_window):
                    for fi in range(n_in):
                        raw = entries[(t, fi)].get().strip()
                        if not raw:
                            result_status.configure(
                                text=f"请输入 t-{t} 的 '{orig_input_feats[fi]}' 值",
                                text_color="#EF4444")
                            return
                        try:
                            window[t, fi] = float(raw)
                        except ValueError:
                            result_status.configure(
                                text=f"t-{t} '{orig_input_feats[fi]}': '{raw}' 不是有效数字",
                                text_color="#EF4444")
                            return

                try:
                    if has_external:
                        flat = []
                        for fi in range(n_in):
                            col_vals = window[:, fi]
                            for lag_offset in range(lag_window):
                                flat.append(col_vals[-(lag_offset + 1)])
                        X_step = np.array(flat).reshape(1, -1)
                        preds = mh.predict(X_step)
                        all_preds = [preds.ravel()]
                        total_steps = 1
                    else:
                        predictions = recursive_predict(mh, window, fh, n_in)
                        all_preds = [predictions[s] for s in range(fh)]
                        total_steps = fh

                    # Update status
                    result_status.configure(text="预测完成", text_color=COLORS['success'])

                    # Rebuild result cards
                    for card in placeholder_cards:
                        card.destroy()
                    placeholder_cards.clear()

                    ts_card_h = 68 + max(0, (n_out - 1) * 18)
                    for step in range(total_steps):
                        card = ctk.CTkFrame(cards_frame, fg_color="#FFFFFF",
                                            corner_radius=8,
                                            border_width=1, border_color="#E5E7EB",
                                            width=110, height=ts_card_h)
                        card.pack(side=tk.LEFT, padx=8, pady=(0, 8))
                        card.pack_propagate(False)

                        step_label = "t+1" if has_external else f"t+{step + 1}"
                        ctk.CTkLabel(card, text=step_label,
                                     font=ctk.CTkFont("Microsoft YaHei", size=11),
                                     text_color=COLORS['hint']).pack(pady=(6, 2))

                        if n_out == 1:
                            val = float(all_preds[step][0])
                            ctk.CTkLabel(card, text=f"{val:.4f}",
                                         font=ctk.CTkFont("Microsoft YaHei", size=18,
                                                          weight="bold"),
                                         text_color=COLORS['primary']).pack(
                                             pady=(0, 8), padx=14)
                        else:
                            for oi, out_name in enumerate(output_feats):
                                val = float(all_preds[step][oi])
                                display = out_name[:8]
                                ctk.CTkLabel(
                                    card,
                                    text=f"{display} {val:.4f}",
                                    font=ctk.CTkFont("Microsoft YaHei", size=10),
                                    text_color=COLORS['text']).pack(pady=2, padx=8)

                except Exception as e:
                    result_status.configure(text="预测失败", text_color="#EF4444")
                    for card in placeholder_cards:
                        card.destroy()
                    placeholder_cards.clear()
                    err_card = ctk.CTkFrame(cards_frame, fg_color="#FFFFFF",
                                            corner_radius=8,
                                            border_width=1, border_color="#EF4444",
                                            width=110, height=68)
                    err_card.pack(side=tk.LEFT, padx=8, pady=(0, 8))
                    err_card.pack_propagate(False)
                    ctk.CTkLabel(err_card, text=str(e)[:60],
                                 font=ctk.CTkFont("Microsoft YaHei", size=11),
                                 text_color="#EF4444").pack(pady=16, padx=12)
                    placeholder_cards.append(err_card)
            finally:
                result_container.update_idletasks()

        predict_btn.configure(command=on_forecast)

    def _center_popup(self, popup, width=300, height=120):
        """将弹窗居中显示在主窗口中央"""
        popup.update_idletasks()  # 确保窗口尺寸已计算

        # 获取主窗口位置和大小
        main_x = self.root.winfo_x()
        main_y = self.root.winfo_y()
        main_width = self.root.winfo_width()
        main_height = self.root.winfo_height()

        # 计算弹窗居中位置
        popup_x = main_x + (main_width - width) // 2
        popup_y = main_y + (main_height - height) // 2

        popup.geometry(f"{width}x{height}+{popup_x}+{popup_y}")

    def _show_info(self, msg):
        """显示信息弹窗（居中显示，保留标题栏）"""
        popup = ctk.CTkToplevel(self.root)
        popup.title("提示")
        popup.resizable(False, False)

        # 根据消息长度动态计算宽度和高度
        lines = msg.split('\n')
        max_line_len = max(len(line) for line in lines) if lines else 0
        line_count = len(lines)

        # 宽度：每字符约12像素，最小280，最大450
        width = min(450, max(280, max_line_len * 12 + 40))
        # 高度：最小130，每行增加30像素
        height = max(130, 90 + line_count * 30)

        # 居中显示
        popup.transient(self.root)
        popup.grab_set()
        self._center_popup(popup, width, height)

        ctk.CTkLabel(popup, text=msg,
                    font=ctk.CTkFont("Microsoft YaHei", size=13),
                    text_color=COLORS['text']).pack(pady=25, expand=True)

        ctk.CTkButton(popup, text="确定", width=120, height=36,
                      fg_color=COLORS['primary'], hover_color="#005BB7",
                      font=ctk.CTkFont("Microsoft YaHei", size=13),
                      corner_radius=8,
                      command=popup.destroy).pack(pady=15)

    def _show_error(self, msg):
        """显示错误弹窗（居中显示，保留标题栏）"""
        popup = ctk.CTkToplevel(self.root)
        popup.title("错误")
        popup.resizable(False, False)

        # 根据消息长度动态计算宽度和高度
        lines = msg.split('\n')
        max_line_len = max(len(line) for line in lines) if lines else 0
        line_count = len(lines)

        # 宽度：每字符约12像素，最小280，最大450
        width = min(450, max(280, max_line_len * 12 + 40))
        # 高度：最小130，每行增加30像素
        height = max(130, 90 + line_count * 30)

        # 居中显示
        popup.transient(self.root)
        popup.grab_set()
        self._center_popup(popup, width, height)

        ctk.CTkLabel(popup, text=msg,
                    font=ctk.CTkFont("Microsoft YaHei", size=13),
                    text_color="#EF4444").pack(pady=25, expand=True)

        ctk.CTkButton(popup, text="确定", width=120, height=36,
                      fg_color="#F3F4F6", hover_color="#E5E7EB",
                      text_color=COLORS['text'],
                      font=ctk.CTkFont("Microsoft YaHei", size=13),
                      corner_radius=8,
                      command=popup.destroy).pack(pady=15)

    def run(self):
        self.root.mainloop()


if __name__ == '__main__':
    app = MLTrainingApp()
    app.run()