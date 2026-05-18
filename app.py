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
from model_handler import (ModelHandler, ClusterHandler,
                           DimReductionHandler, TrainingCancelled)

# 动态加载算法配置 — 新 API
from algorithms import (
    ALGO_CONFIGS,
    GLOBAL_ITER_MAPPING,
    get_categories,
    get_category_label,
    get_algorithms_by_category,
    is_supervised,
)


# ========== 颜色配置 ==========
COLORS = {
    'title': '#2D3436',        # 标题深色
    'text': '#374151',         # 正文
    'hint': '#6B7280',         # 占位提示（满足 WCAG AA 对比度要求）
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

    def __init__(self, master, feature_name, on_change_callback, show_output=True,
                 is_numeric=True, is_unsupervised=False, **kwargs):
        super().__init__(master, fg_color="transparent", corner_radius=4, **kwargs)

        self.feature_name = feature_name
        self.on_change = on_change_callback
        self.show_output = show_output
        self.is_numeric = is_numeric

        # 无监督模式下非数值列：红色文字 + 禁用复选框 + 前置拦截
        name_color = COLORS['text'] if is_numeric else "#EF4444"
        prefix = "" if is_numeric else "⚠ "

        self.name_label = create_truncated_label(self, prefix + feature_name, 24,
                            font=ctk.CTkFont("Microsoft YaHei", size=13),
                            text_color=name_color,
                            label_width=200,
                            side=tk.LEFT, padx=(8, 0))

        # 右侧固定区域
        right_fixed = ctk.CTkFrame(self, fg_color="transparent")
        right_fixed.pack(side=tk.RIGHT, padx=(0, 16))

        # X输入复选框：非数值列在无监督模式下禁用
        cb_state = "disabled" if (is_unsupervised and not is_numeric) else "normal"
        self.input_var = tk.BooleanVar()
        self.input_cb = ctk.CTkCheckBox(
            right_fixed, text="", variable=self.input_var,
            width=20, checkbox_width=16, checkbox_height=16,
            command=self._on_check,
            state=cb_state,
            fg_color=COLORS['primary'], hover_color="#005BB7",
            border_color="#EF4444" if not is_numeric else "#D1D5DB",
            corner_radius=3
        )
        x_padx = (0, 8) if show_output else (0, 0)
        self.input_cb.pack(side=tk.LEFT, padx=x_padx)

        # Y输出复选框（仅监督学习显示，Pitfall 8）
        self.output_var = tk.BooleanVar()
        self.output_cb = ctk.CTkCheckBox(
            right_fixed, text="", variable=self.output_var,
            width=20, checkbox_width=16, checkbox_height=16,
            command=self._on_check,
            fg_color=COLORS['success'], hover_color="#059669",
            border_color="#D1D5DB", corner_radius=3
        )
        if self.show_output:
            self.output_cb.pack(side=tk.LEFT)

    def _on_check(self):
        self._update_style()
        self.on_change()

    def _update_style(self):
        """选中时改变背景色 + 文字颜色/字重（双重视觉反馈）"""
        is_input = self.input_var.get()
        is_output = self.output_var.get()

        if is_input and is_output:
            self.configure(fg_color="#E0E7FF")  # 混合色
            self.name_label.configure(text_color="#3730A3", font=ctk.CTkFont("Microsoft YaHei", size=13, weight="bold"))
        elif is_input:
            self.configure(fg_color=COLORS['selected_input'])
            self.name_label.configure(text_color=COLORS['primary'], font=ctk.CTkFont("Microsoft YaHei", size=13, weight="bold"))
        elif is_output:
            self.configure(fg_color=COLORS['selected_output'])
            self.name_label.configure(text_color=COLORS['success'], font=ctk.CTkFont("Microsoft YaHei", size=13, weight="bold"))
        else:
            self.configure(fg_color="transparent")
            self.name_label.configure(text_color=COLORS['text'], font=ctk.CTkFont("Microsoft YaHei", size=13))

    def get_state(self):
        return {'input': self.input_var.get(), 'output': self.output_var.get()}


# ========== 悬停提示工具类 ==========
class ToolTip:
    """鼠标悬停显示完整文本的提示框（解决特征名截断问题）"""

    def __init__(self, widget, text, delay_ms=400):
        self.widget = widget
        self.text = text
        self.delay_ms = delay_ms
        self.tip_window = None
        self._after_id = None
        widget.bind('<Enter>', self._schedule_show)
        widget.bind('<Leave>', self._hide)
        widget.bind('<Button-1>', self._hide)

        # 绑定父窗口销毁事件，防止模态弹窗关闭后 ToolTip 幽灵残留
        parent = widget.winfo_toplevel()
        if parent:
            parent.bind('<Destroy>', lambda e: self._destroy())

    def _schedule_show(self, event=None):
        self._after_id = self.widget.after(self.delay_ms, self._show)

    def _show(self):
        if self.tip_window:
            return
        x = self.widget.winfo_rootx() + 10
        y = self.widget.winfo_rooty() + self.widget.winfo_height() + 4
        self.tip_window = tw = tk.Toplevel(self.widget)
        tw.wm_overrideredirect(True)
        tw.wm_geometry(f"+{x}+{y}")
        tw.attributes('-topmost', True)
        label = tk.Label(tw, text=self.text, justify=tk.LEFT,
                         background="#FFFFE0", foreground="#374151",
                         relief=tk.SOLID, borderwidth=1,
                         font=('Microsoft YaHei', 10),
                         wraplength=400)
        label.pack(padx=4, pady=2)

    def _hide(self, event=None):
        if self._after_id:
            self.widget.after_cancel(self._after_id)
            self._after_id = None
        if self.tip_window:
            self.tip_window.destroy()
            self.tip_window = None

    def _destroy(self):
        """父窗口销毁时强制清理 ToolTip"""
        if self._after_id:
            self.widget.after_cancel(self._after_id)
            self._after_id = None
        if self.tip_window:
            try:
                self.tip_window.destroy()
            except tk.TclError:
                pass
            self.tip_window = None


# ========== 公共工具：统管截断标签 + ToolTip ==========
def create_truncated_label(parent, text, max_len, font=None, text_color=None,
                           label_width=None, anchor="w", **pack_kwargs):
    """
    创建标签，超长自动截断并绑定 ToolTip。
    所有界面中出现 ".." 的地方统一走这个入口，杜绝遗漏。
    """
    display = text if len(text) <= max_len else text[:max_len] + ".."
    kwargs = dict(anchor=anchor)
    if font:
        kwargs['font'] = font
    if text_color:
        kwargs['text_color'] = text_color
    if label_width:
        kwargs['width'] = label_width

    label = ctk.CTkLabel(parent, text=display, **kwargs)
    if pack_kwargs:
        label.pack(**pack_kwargs)

    if len(text) > max_len:
        ToolTip(label, text)  # 截断即绑定，无遗漏

    return label


class MLTrainingApp:
    """机器学习训练应用"""

    def __init__(self):
        ctk.set_appearance_mode("light")
        ctk.set_default_color_theme("blue")

        self.root = ctk.CTk()
        self.root.title("ML Model Lab")
        self.root.geometry("1100x750")
        self.root.configure(fg_color="#F0F2F5")

        self.data_handler = DataHandler()
        self.model_handler = ModelHandler()
        self.cluster_handler = None      # 聚类处理器（按需创建）
        self.dim_reduction_handler = None  # 降维处理器（按需创建）
        self._active_handler = self.model_handler  # 当前活跃的处理器引用

        self.file_path = None
        self.input_features = []
        self.output_features = []
        self.metrics = None
        self.cluster_metrics = None
        self.feature_rows = {}

        # 两级算法选择状态
        self.current_category = 'regression'
        self.current_algo = ''
        self.current_algo_key = ''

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

        # 内存监控标签（极简：仅显示 RSS 占用）
        self.mem_label = ctk.CTkLabel(navbar, text="",
                                       font=ctk.CTkFont("Microsoft YaHei", size=10),
                                       text_color=COLORS['hint'])
        self.mem_label.pack(side=tk.RIGHT, padx=(0, 8))
        self._update_mem_display()

        # 主内容区 - 4:6 黄金非对称布局
        main = ctk.CTkFrame(self.root, fg_color="#F0F2F5")
        main.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)  # 统一外边距20px

        # uniform 保证严格 4:6 比例，不受子控件内容变化影响
        main.grid_columnconfigure(0, weight=4, uniform="main_col")
        main.grid_columnconfigure(1, weight=6, uniform="main_col")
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

        self.header_x_label = ctk.CTkLabel(header_right, text="X",
                    font=ctk.CTkFont("Microsoft YaHei", size=13, weight="bold"),
                    text_color=COLORS['title'], width=20, anchor="center")
        self.header_x_label.pack(side=tk.LEFT, padx=(0, 8))

        self.header_y_label = ctk.CTkLabel(header_right, text="Y",
                    font=ctk.CTkFont("Microsoft YaHei", size=13, weight="bold"),
                    text_color=COLORS['title'], width=20, anchor="center")
        self.header_y_label.pack(side=tk.LEFT)

        self.feature_list = ctk.CTkScrollableFrame(feature, fg_color="#F9FAFB", corner_radius=6)
        self.feature_list.pack(fill=tk.BOTH, expand=True, padx=10, pady=8)

        self.output_status = ctk.CTkLabel(feature, text="已选择: 0个输入, 0个输出",
                                          font=ctk.CTkFont("Microsoft YaHei", size=12, weight="bold"),
                                          text_color=COLORS['text'])
        self.output_status.pack(anchor=tk.W, padx=10, pady=(6, 4))

        # 编码方式选择（Label vs OneHot）
        encode_row = ctk.CTkFrame(feature, fg_color="transparent")
        encode_row.pack(fill=tk.X, padx=10, pady=(0, 12))
        ctk.CTkLabel(encode_row, text="编码方式",
                    font=ctk.CTkFont("Microsoft YaHei", size=11),
                    text_color=COLORS['hint']).pack(side=tk.LEFT)
        self.encode_var = ctk.StringVar(value="Label")
        self.encode_menu = ctk.CTkOptionMenu(
            encode_row, variable=self.encode_var,
            values=["Label", "OneHot"],
            font=ctk.CTkFont("Microsoft YaHei", size=11),
            width=72, height=24, corner_radius=5,
            fg_color="#E5E7EB", button_color="#D1D5DB",
            text_color=COLORS['text'],
            command=self._on_encode_change
        )
        self.encode_menu.pack(side=tk.LEFT, padx=8)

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

        # ── 任务类别选择行 ──
        ctk.CTkLabel(top_frame, text="任务类别",
                    font=ctk.CTkFont("Microsoft YaHei", size=15, weight="bold"),
                    text_color=COLORS['title']).pack(anchor=tk.W, pady=(0, 8))

        cat_row = ctk.CTkFrame(top_frame, fg_color="transparent")
        cat_row.pack(fill=tk.X, pady=(0, 8))

        categories = get_categories()
        category_labels = [get_category_label(c) for c in categories]

        self.category_var = ctk.StringVar(value=category_labels[1])  # 默认"回归算子"
        self.category_menu = ctk.CTkOptionMenu(
            cat_row, variable=self.category_var,
            values=category_labels,
            font=ctk.CTkFont("Microsoft YaHei", size=12),
            width=100, height=34, corner_radius=8,
            fg_color=COLORS['primary'], button_color="#005BB7",
            dropdown_fg_color="#FFFFFF",
            command=self._on_category_change
        )
        self.category_menu.pack(side=tk.LEFT)

        # ── 算法选择行 ──
        algo_row = ctk.CTkFrame(top_frame, fg_color="transparent")
        algo_row.pack(fill=tk.X, pady=(0, 12))

        ctk.CTkLabel(algo_row, text="算法选择", width=60, anchor="w",
                    font=ctk.CTkFont("Microsoft YaHei", size=12, weight="bold"),
                    text_color=COLORS['title']).pack(side=tk.LEFT)

        self.algo_var = ctk.StringVar()
        self.algo_menu = ctk.CTkOptionMenu(
            algo_row, variable=self.algo_var,
            values=[],  # 由 _on_category_change 动态填充
            font=ctk.CTkFont("Microsoft YaHei", size=12),
            width=200, height=34, corner_radius=8,
            fg_color=COLORS['primary'], button_color="#005BB7",
            dropdown_fg_color="#FFFFFF",
            command=self._on_algo_change
        )
        self.algo_menu.pack(side=tk.LEFT, padx=4)

        # 训练中参数锁定提示条（初始隐藏 — CTkFrame 包裹确保 fill=X 生效）
        self.lock_notice = ctk.CTkFrame(top_frame, fg_color=COLORS['warning'],
                                        corner_radius=6)
        ctk.CTkLabel(self.lock_notice,
                     text="⏳ 模型训练中，所有参数已锁定不可修改",
                     font=ctk.CTkFont("Microsoft YaHei", size=12, weight="bold"),
                     text_color="#FFFFFF",
                     ).pack(padx=12, pady=6)

        # 时间序列开关（仅回归类别可见，由 _switch_task_mode 控制显隐）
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
        self.param_card = ctk.CTkFrame(top_frame, fg_color=COLORS['card_bg'], corner_radius=8)
        self.param_card.pack(fill=tk.BOTH, expand=True, pady=(0, 0))

        ctk.CTkLabel(self.param_card, text="参数配置",
                    font=ctk.CTkFont("Microsoft YaHei", size=14, weight="bold"),
                    text_color=COLORS['title']).pack(anchor=tk.W, padx=12, pady=(12, 6))

        self.param_container = ctk.CTkScrollableFrame(self.param_card, fg_color="transparent")
        self.param_container.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 12))

        # TS 参数控件引用（由 _render_params 动态创建/销毁）
        self.ts_date_dropdown = None
        self.ts_lag_slider = None
        self.ts_lag_label = None
        self.ts_fh_slider = None
        self.ts_fh_label = None
        self.ts_freq_dropdown = None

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
        self.cards_frame = ctk.CTkFrame(bottom_frame, fg_color="transparent")
        self.cards_frame.pack(fill=tk.X, pady=(0, 4))

        self.r2_card = ModernMetricsCard(self.cards_frame, "R²", metric_type="r2")
        self.r2_card.pack(side=tk.LEFT, padx=(0, 10), fill=tk.X, expand=True)

        self.mae_card = ModernMetricsCard(self.cards_frame, "MAE")
        self.mae_card.pack(side=tk.LEFT, padx=10, fill=tk.X, expand=True)

        self.rmse_card = ModernMetricsCard(self.cards_frame, "RMSE")
        self.rmse_card.pack(side=tk.LEFT, padx=(10, 0), fill=tk.X, expand=True)

        # 时间序列指标卡片行（独立一行，初始隐藏，避免单行5卡片压缩）
        self.ts_cards_frame = ctk.CTkFrame(bottom_frame, fg_color="transparent")

        self.mape_card = ModernMetricsCard(self.ts_cards_frame, "MAPE (%)")
        self.mape_card.pack(side=tk.LEFT, padx=(0, 10), fill=tk.X, expand=True)

        self.smape_card = ModernMetricsCard(self.ts_cards_frame, "SMAPE (%)")
        self.smape_card.pack(side=tk.LEFT, padx=(10, 0), fill=tk.X, expand=True)

        # 聚类指标卡片行（初始隐藏，仅聚类类别显示）
        self.cluster_cards_frame = ctk.CTkFrame(bottom_frame, fg_color="transparent")

        self.silhouette_card = ModernMetricsCard(self.cluster_cards_frame, "轮廓系数")
        self.silhouette_card.pack(side=tk.LEFT, padx=(0, 10), fill=tk.X, expand=True)

        self.db_card = ModernMetricsCard(self.cluster_cards_frame, "DB指数")
        self.db_card.pack(side=tk.LEFT, padx=10, fill=tk.X, expand=True)

        self.cluster_count_card = ModernMetricsCard(self.cluster_cards_frame, "簇数")
        self.cluster_count_card.pack(side=tk.LEFT, padx=(10, 0), fill=tk.X, expand=True)

        # 降维指标卡片行（初始隐藏，仅降维类别显示）
        self.dim_reduction_cards_frame = ctk.CTkFrame(bottom_frame, fg_color="transparent")

        self.variance_card = ModernMetricsCard(self.dim_reduction_cards_frame, "解释方差比")
        self.variance_card.pack(side=tk.LEFT, padx=(0, 10), fill=tk.X, expand=True)

        self.components_card = ModernMetricsCard(self.dim_reduction_cards_frame, "目标维度")
        self.components_card.pack(side=tk.LEFT, padx=(10, 0), fill=tk.X, expand=True)

        # 说明文字
        ctk.CTkLabel(bottom_frame, text="训练完成后，指标将自动更新",
                    font=ctk.CTkFont("Microsoft YaHei", size=12),
                    text_color=COLORS['hint']).pack(anchor=tk.W)

        # 初始化默认类别 → 触发算法列表填充和首屏渲染
        self._on_category_change(self.category_var.get())

        return panel

    def _render_params(self, algo):
        """动态渲染参数配置（含全局迭代次数、神经网络动态层数、时间序列参数）"""
        for w in self.param_container.winfo_children():
            w.destroy()

        self.param_widgets = {}

        # ===== 全局迭代参数（统一UI） =====
        iter_config = GLOBAL_ITER_MAPPING.get(self.current_algo_key)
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
        algo_config = ALGO_CONFIGS.get(self.current_algo_key, {})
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

                    # 神经元数量输入框（含实时校验：非法输入边框变红）
                    default_val = default_vals[i] if default_vals and i < len(default_vals) else 64
                    entry = ctk.CTkEntry(row, width=80, height=24, corner_radius=5,
                                        fg_color="#E5E7EB", border_color="#D1D5DB",
                                        text_color=COLORS['text'])
                    entry.insert(0, str(default_val))
                    # 实时校验：非纯正整数 → 红色边框警示
                    def _make_validate(e):
                        def _validate(event=None):
                            raw = e.get().strip()
                            if raw and raw.isdigit() and int(raw) > 0:
                                e.configure(border_color="#D1D5DB")
                            else:
                                e.configure(border_color="#EF4444")
                        return _validate
                    entry.bind('<KeyRelease>', _make_validate(entry))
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

            ctk.CTkLabel(row, text=cfg.get('label', name), width=80, anchor="w",
                        font=ctk.CTkFont("Microsoft YaHei", size=12, weight="bold"),
                        text_color=COLORS['title']).pack(side=tk.LEFT)

            param_type = cfg.get('type', 'select')
            widget = None

            # float/int → slider+entry; select → dropdown; boolean → True/False dropdown
            if param_type in ('slider', 'float', 'int'):
                is_float = param_type == 'float' or name in float_params
                slider = ctk.CTkSlider(row, from_=cfg['min'], to=cfg['max'],
                                       width=100, height=20, corner_radius=5,
                                       fg_color="#E5E7EB", progress_color=COLORS['primary'],
                                       button_color=COLORS['primary'])
                slider.set(cfg['default'])

                if is_float:
                    default_text = f"{cfg['default']:.2f}"
                    val_entry = ctk.CTkEntry(row, width=55, height=24, corner_radius=4,
                                            fg_color="#FFFFFF", border_color="#D1D5DB",
                                            text_color=COLORS['text'],
                                            font=ctk.CTkFont("Microsoft YaHei", size=11))
                    val_entry.insert(0, default_text)
                    slider.configure(command=lambda v, e=val_entry: self._slider_to_entry(v, e, is_float=True))
                else:
                    val_entry = ctk.CTkEntry(row, width=45, height=24, corner_radius=4,
                                            fg_color="#FFFFFF", border_color="#D1D5DB",
                                            text_color=COLORS['text'],
                                            font=ctk.CTkFont("Microsoft YaHei", size=11))
                    val_entry.insert(0, str(int(cfg['default'])))
                    slider.configure(command=lambda v, e=val_entry: self._slider_to_entry(v, e, is_float=False))

                val_entry.bind('<Return>',
                    lambda e, s=slider, mn=cfg['min'], mx=cfg['max'], fl=is_float:
                    self._entry_to_slider(e.widget, s, mn, mx, fl))
                val_entry.bind('<FocusOut>',
                    lambda e, s=slider, mn=cfg['min'], mx=cfg['max'], fl=is_float:
                    self._entry_to_slider(e.widget, s, mn, mx, fl))

                slider.pack(side=tk.LEFT, padx=8)
                val_entry.pack(side=tk.LEFT, padx=4)
                self.param_widgets[name] = val_entry
                self.param_widgets[f'_slider_{name}'] = slider

            elif param_type in ('dropdown', 'select'):
                widget = ctk.CTkOptionMenu(row, values=cfg['options'],
                                           width=100, height=24, corner_radius=5,
                                           fg_color="#E5E7EB", button_color="#D1D5DB",
                                           text_color=COLORS['text'])
                widget.set(cfg['default'])
                widget.pack(side=tk.LEFT, padx=8)
                self.param_widgets[name] = widget

            elif param_type == 'boolean':
                widget = ctk.CTkOptionMenu(row, values=["True", "False"],
                                           width=100, height=24, corner_radius=5,
                                           fg_color="#E5E7EB", button_color="#D1D5DB",
                                           text_color=COLORS['text'])
                widget.set(str(cfg['default']))
                widget.pack(side=tk.LEFT, padx=8)
                self.param_widgets[name] = widget

            elif param_type == 'entry':
                widget = ctk.CTkEntry(row, width=100, height=24, corner_radius=5,
                                      fg_color="#E5E7EB", border_color="#D1D5DB",
                                      text_color=COLORS['text'])
                widget.insert(0, str(cfg['default']))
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

    # ─── 两级选择器回调 ───

    def _on_category_change(self, selected_label):
        """大类切换：分类/回归/聚类/降维 → 联动算法列表 + UI状态机"""
        categories = get_categories()
        category_key = None
        for c in categories:
            if get_category_label(c) == selected_label:
                category_key = c
                break
        if category_key is None:
            return

        self.current_category = category_key

        # 获取该类别下的所有算法并更新二级菜单
        algos = get_algorithms_by_category(category_key)
        algo_names = list(algos.keys())

        self.algo_menu.configure(values=algo_names)
        if algo_names:
            self.algo_var.set(algo_names[0])
            self._on_algo_change(algo_names[0])

        # 驱动 UI 状态机（显隐控件、重置幽灵变量）
        self._switch_task_mode(category_key)

    def _on_algo_change(self, selected_algo_name):
        """算法切换（在当前类别内）"""
        self.current_algo = selected_algo_name
        self.current_algo_key = f"{self.current_category}:{selected_algo_name}"
        self._render_params(selected_algo_name)

    def _on_ts_toggle(self):
        """时间序列模式切换（仅回归有效）"""
        self.is_time_series = self.ts_toggle_var.get()
        self._render_params(self.current_algo)

    def _on_encode_change(self, method):
        """编码方式切换：Label ↔ OneHot。如有已加载数据则重新编码并刷新特征列表。"""
        old_method = self.data_handler.encode_method
        new_method = 'label' if method == 'Label' else 'onehot'
        if old_method == new_method:
            return
        self.data_handler.encode_method = new_method
        if self.data_handler.data is not None and self.file_path is not None:
            # 保存完整状态，失败时完整回滚（防止 numeric_cols 等被部分覆盖）
            saved_data = self.data_handler.data.copy() if self.data_handler.data is not None else None
            saved_numeric = list(self.data_handler.numeric_cols)
            saved_categorical = list(self.data_handler.categorical_cols)
            saved_encoders = dict(self.data_handler.encoders)
            try:
                self.data_handler.load_file(self.file_path)
                self._update_features()
                if self.ts_date_dropdown is not None:
                    date_cols = self.data_handler.get_potential_date_columns()
                    if date_cols:
                        self.ts_date_dropdown.configure(values=date_cols)
                        self.ts_date_dropdown.set(date_cols[0])
                self._show_info(
                    f"已切换为{'OneHot独热编码' if new_method == 'onehot' else 'Label标签编码'}。\n"
                    f"{'每类别展开为独立0/1列，适合线性模型/神经网络。' if new_method == 'onehot' else '每类别映射为整数，适合树模型。'}"
                )
            except Exception as e:
                # 完整回滚所有状态
                self.data_handler.data = saved_data
                self.data_handler.numeric_cols = saved_numeric
                self.data_handler.categorical_cols = saved_categorical
                self.data_handler.encoders = saved_encoders
                self.data_handler.encode_method = old_method
                self._show_error(f"重新编码失败: {e}", str(e))

    def _switch_task_mode(self, category_key):
        """UI 状态机：控件显隐 + 幽灵变量重置 (P7/P8 坑点防护)"""
        is_sup = is_supervised(category_key)

        # ═══════════════════════════════════════════
        # 幽灵变量重置 (Pitfall 7)
        # ═══════════════════════════════════════════
        if not is_sup:
            # 无监督：强制关闭所有监督专属状态
            self.ts_toggle_var.set(False)
            self.is_time_series = False
            self._has_external_vars = False
            self._ts_last_window = None
            self.test_ratio.set("0.2")
            self.shuffle_var.set(True)
            # 清空 Y 列选择
            self.output_features = []
            for row in self.feature_rows.values():
                row.output_var.set(False)
                row._update_style()
            nn_count = sum(1 for r in self.feature_rows.values() if not r.is_numeric)
            base = f"已选择: {len(self.input_features)}个特征 | 无监督模式无需选择Y列"
            if nn_count > 0:
                base += f" | ⚠ {nn_count}个非数值列已禁用(需开启OneHot编码)"
            self.output_status.configure(text=base)

        if category_key != 'regression':
            # 非回归：强制关闭时序
            self.ts_toggle_var.set(False)
            self.is_time_series = False

        # 聚类/降维：Label 编码会制造伪距离（北京=0,上海=1 → 距离=1），自动切换 OneHot
        if not is_sup and self.data_handler.encode_method == 'label':
            self._on_encode_change('OneHot')

        # ═══════════════════════════════════════════
        # 控件显隐控制
        # ═══════════════════════════════════════════
        if is_sup:
            self.test_ratio.pack(side=tk.LEFT, padx=8)
            self.shuffle_cb.pack(side=tk.LEFT, padx=8)
            self.train_btn.configure(text="开始训练")
            # 表头 X → Y 顺序显示
            self.header_y_label.pack_forget()
            self.header_x_label.pack_forget()
            self.header_x_label.pack(side=tk.LEFT, padx=(0, 8))
            self.header_y_label.pack(side=tk.LEFT)
        else:
            self.test_ratio.pack_forget()
            self.shuffle_cb.pack_forget()
            action_text = "开始聚类" if category_key == 'clustering' else "开始降维"
            self.train_btn.configure(text=action_text)
            # 表头 Y 列隐藏，X 列移除多余间距
            self.header_y_label.pack_forget()
            self.header_x_label.pack_forget()
            self.header_x_label.pack(side=tk.LEFT, padx=(0, 0))

        # 时间序列开关（仅回归）
        if category_key == 'regression':
            self.ts_toggle.pack(side=tk.LEFT, padx=16)
        else:
            self.ts_toggle.pack_forget()

        # 特征选择池 Y列表头 — 基于 FeatureRow 的 show_output 在 _update_features 中处理
        # 这里先触发特征列表重建
        if self.data_handler.data is not None:
            self._update_features()

        # 性能看板
        self._switch_metrics_panel(category_key)

    def _switch_metrics_panel(self, category_key):
        """根据类别切换指标卡片行"""
        self.cards_frame.pack_forget()
        if hasattr(self, 'ts_cards_frame'):
            self.ts_cards_frame.pack_forget()
        if hasattr(self, 'cluster_cards_frame'):
            self.cluster_cards_frame.pack_forget()
        if hasattr(self, 'dim_reduction_cards_frame'):
            self.dim_reduction_cards_frame.pack_forget()

        if category_key in ('classification', 'regression'):
            self.cards_frame.pack(fill=tk.X, pady=(0, 4))
            if category_key == 'classification':
                self.r2_card.set_title("F1")
                self.mae_card.set_title("Accuracy")
                self.rmse_card.set_title("--")
            else:
                self.r2_card.set_title("R²")
                self.mae_card.set_title("MAE")
                self.rmse_card.set_title("RMSE")
        elif category_key == 'clustering':
            if hasattr(self, 'cluster_cards_frame'):
                self.cluster_cards_frame.pack(fill=tk.X, pady=(0, 4))
        elif category_key == 'dimensionality_reduction':
            if hasattr(self, 'dim_reduction_cards_frame'):
                self.dim_reduction_cards_frame.pack(fill=tk.X, pady=(0, 4))

        # 重置标签
        self.algo_tag.configure(text="", text_color=COLORS['hint'])

    @staticmethod
    def _slider_to_entry(value, entry, is_float):
        """Slider → Entry: 拖动滑块时同步更新输入框"""
        if is_float:
            entry.delete(0, 'end')
            entry.insert(0, f"{value:.2f}")
        else:
            entry.delete(0, 'end')
            entry.insert(0, str(int(value)))

    @staticmethod
    def _entry_to_slider(entry, slider, min_val, max_val, is_float):
        """Entry → Slider: 手动输入数值时同步滑块位置。非法输入自动回滚。"""
        raw = entry.get().strip()
        if not raw:
            # 空输入 → 回滚到当前滑块值
            cur = slider.get()
            entry.delete(0, 'end')
            entry.insert(0, f"{cur:.2f}" if is_float else str(int(cur)))
            return
        try:
            val = float(raw)
            val = max(min_val, min(max_val, val))
            slider.set(val)
            entry.delete(0, 'end')
            entry.insert(0, f"{val:.2f}" if is_float else str(int(val)))
        except ValueError:
            # 非法字符 → 回滚到当前滑块值
            cur = slider.get()
            entry.delete(0, 'end')
            entry.insert(0, f"{cur:.2f}" if is_float else str(int(cur)))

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

        # 保存当前状态，失败时完整回滚
        saved_data = self.data_handler.data.copy() if self.data_handler.data is not None else None
        saved_numeric = list(self.data_handler.numeric_cols)
        saved_categorical = list(self.data_handler.categorical_cols)
        saved_encoders = dict(self.data_handler.encoders)
        try:
            self.data_handler.load_file(file_path)
            self.file_path = file_path
            shape = self.data_handler.get_data_shape()
            self.status_label.configure(text=f"{os.path.basename(file_path)} | {shape[0]}行 {shape[1]}列")
            self._update_features()

            if self.ts_date_dropdown is not None and self.data_handler.data is not None:
                date_cols = self.data_handler.get_potential_date_columns()
                if date_cols:
                    self.ts_date_dropdown.configure(values=date_cols)
                    self.ts_date_dropdown.set(date_cols[0])
        except Exception as e:
            self.data_handler.data = saved_data
            self.data_handler.numeric_cols = saved_numeric
            self.data_handler.categorical_cols = saved_categorical
            self.data_handler.encoders = saved_encoders
            self._show_error(f"加载失败: {e}", str(e))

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

        show_y = is_supervised(self.current_category)
        is_unsup = not show_y
        df = self.data_handler.data

        for feat in self.data_handler.get_features():
            is_num = True
            if df is not None and feat in df.columns:
                is_num = np.issubdtype(df[feat].dtype, np.number)
            row = FeatureRow(self.feature_list, feat, self._on_feature_change,
                            show_output=show_y, is_numeric=is_num,
                            is_unsupervised=is_unsup)
            row.pack(fill=tk.X, pady=1)
            self.feature_rows[feat] = row

        self._update_status()

    def _on_feature_change(self):
        self.input_features = [f for f, r in self.feature_rows.items() if r.get_state()['input']]
        self.output_features = [f for f, r in self.feature_rows.items() if r.get_state()['output']]
        self._update_status()

    def _update_status(self):
        is_unsup = not is_supervised(self.current_category)
        nn_count = sum(1 for r in self.feature_rows.values() if not r.is_numeric)
        base = f"已选择: {len(self.input_features)}个输入, {len(self.output_features)}个输出"
        if is_unsup and nn_count > 0:
            base += f" | ⚠ {nn_count}个非数值列已禁用(需开启OneHot编码)"
        self.output_status.configure(text=base)

    def _start_training(self):
        if self._training_in_progress:
            return
        if self.data_handler.data is None:
            self._show_error("请先上传数据！", "Please upload a dataset first.")
            return
        if not self.input_features:
            self._show_error("请选择输入特征！", "Please select input features (X).")
            return

        is_sup = is_supervised(self.current_category)
        if is_sup and not self.output_features:
            self._show_error("请选择输出目标(Y)！", "Please select output targets (Y).")
            return

        # 无监督：非数值列预检 (Pitfall 1)
        if not is_sup:
            df = self.data_handler.data
            non_numeric = []
            for col in self.input_features:
                if col in df.columns and not np.issubdtype(df[col].dtype, np.number):
                    non_numeric.append(col)
            if non_numeric:
                self._show_error(
                    f"以下列包含非数值数据，{self.current_category}算法无法处理:\n"
                    f"{', '.join(non_numeric[:5])}"
                    f"{'...' if len(non_numeric) > 5 else ''}\n\n"
                    f"请取消勾选这些列。",
                    f"The following columns contain non-numeric data, "
                    f"which the {self.current_category} algorithm cannot process:\n"
                    f"{', '.join(non_numeric[:5])}"
                    f"{'...' if len(non_numeric) > 5 else ''}\n\n"
                    f"Please deselect these columns."
                )
                return

        # 主线程收集参数（tkinter 控件读取必须在主线程）
        params = self._collect_params()

        self._training_in_progress = True
        self._lock_ui(True)

        status_text = "⏳ 训练中，参数已锁定..."
        if not is_sup:
            status_text = "⏳ 分析中，参数已锁定..."
        self.status_label.configure(
            text=status_text, text_color=COLORS['warning'],
        )
        # 仅在预期耗时较长的操作中显示取消按钮，避免快速任务闪烁
        data_rows = len(self.data_handler.data) if self.data_handler.data is not None else 0
        is_heavy = (self.current_algo_key in self.MEMORY_HEAVY_ALGOS
                    or data_rows > 2000
                    or is_sup)
        if is_heavy:
            self.cancel_btn.pack(side=tk.RIGHT, padx=(0, 8))
            self.cancel_btn.configure(state="normal")
        self.progress.set(0.1)

        if not is_sup:
            # 无监督路径：主线程创建 handler，传入线程
            if self.current_category == 'clustering':
                self.cluster_handler = ClusterHandler()
                self._active_handler = self.cluster_handler
                threading.Thread(target=self._cluster_thread,
                                 args=(params,), daemon=True).start()
            else:
                self.dim_reduction_handler = DimReductionHandler()
                self._active_handler = self.dim_reduction_handler
                threading.Thread(target=self._dim_reduction_thread,
                                 args=(params,), daemon=True).start()
        else:
            self._active_handler = self.model_handler
            threading.Thread(target=self._train_thread,
                             args=(params,), daemon=True).start()

    def _lock_ui(self, lock):
        """训练时锁定/解锁全部参数控件（类别感知）"""
        state = "disabled" if lock else "normal"
        fg = "#9CA3AF" if lock else COLORS['primary']
        is_sup = is_supervised(self.current_category)

        # 训练中提示横幅（插入到 param_card 之前，避免被 expand=True 挤压）
        if lock:
            self.lock_notice.pack(fill=tk.X, pady=(0, 8), before=self.param_card)
        else:
            self.lock_notice.pack_forget()

        # 两级选择器 + 编码方式
        self.category_menu.configure(state=state)
        self.algo_menu.configure(state=state)
        self.encode_menu.configure(state=state)

        # 控件按类别锁定
        if is_sup:
            self.test_ratio.configure(state=state)
            self.shuffle_cb.configure(state=state)
            if self.current_category == 'regression':
                self.ts_toggle.configure(state=state)

        # 训练按钮文字
        if lock:
            btn_text = "训练中..." if is_sup else "分析中..."
        else:
            if is_sup:
                btn_text = "开始训练"
            else:
                btn_text = "开始聚类" if self.current_category == 'clustering' else "开始降维"
        self.train_btn.configure(
            text=btn_text, state=state, fg_color=fg,
            hover_color="#005BB7" if not lock else "#9CA3AF",
        )

        # 锁定/解锁所有参数控件
        for name, w in self.param_widgets.items():
            try:
                if isinstance(w, list):
                    for item in w:
                        try:
                            item.configure(state=state)
                        except Exception:
                            pass
                else:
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

    def _update_mem_display(self):
        """每 3 秒刷新导航栏内存占用显示（psutil 可选依赖）"""
        try:
            import psutil
            proc = psutil.Process()
            rss_mb = proc.memory_info().rss / 1024 / 1024
            self.mem_label.configure(text=f"内存: {rss_mb:.0f} MB")
        except ImportError:
            self.mem_label.configure(text="")
            return  # psutil 未安装则静默跳过，不再重试
        except Exception:
            self.mem_label.configure(text="")
        self.root.after(3000, self._update_mem_display)

    def _set_progress_text(self, text):
        """动态更新进度文本（缓解训练等待焦虑，由后台线程通过 after 调用）"""
        self.status_label.configure(text=text, text_color=COLORS['primary'])

    def _cancel_training(self):
        """取消训练（不立即解锁UI，等待训练线程退出后由 _reset 恢复）"""
        if self._active_handler is not None:
            self._active_handler.cancel_training()
        self.cancel_btn.configure(state="disabled")
        self.status_label.configure(
            text="⏳ 正在取消训练...",
            text_color=COLORS['warning'],
        )

    def _train_thread(self, params):
        try:
            self.root.after(0, lambda: self.progress.set(0.3))
            algo_display = self.current_algo_key.split(':', 1)[-1]
            self.root.after(0, lambda: self._set_progress_text(
                f"正在训练 {algo_display}..."))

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
                self.model_handler.create_model(self.current_algo_key, params)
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
                self.model_handler.create_model(self.current_algo_key, params)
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
        except ImportError as e:
            pkg = str(e).split()[-1] if str(e).split() else "?"
            self.root.after(0, lambda en=str(e): self._show_error(
                f"依赖缺失，请安装: pip install {pkg}", en))
            self.root.after(0, self._reset)
            self.root.after(0, self._clear_training_flag)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.root.after(0, lambda en=str(e): self._show_error(
                f"训练失败: {en}", en))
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
            self.r2_card.set_title("F1")
            self.mae_card.set_title("Accuracy")
            self.rmse_card.set_title("--")
            self.r2_card.set_value(self.metrics.get('F1', 0))
            self.mae_card.set_value(self.metrics.get('Accuracy', 0))
            self.rmse_card.set_value(0)
        else:
            self.r2_card.set_title("R²")
            self.mae_card.set_title("MAE")
            self.rmse_card.set_title("RMSE")
            self.r2_card.set_value(self.metrics['R2'])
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

        self._reset(keep_ts_cards=has_ts)

        # 训练完成后启用推理按钮
        self.inference_btn.configure(
            state="normal", fg_color=COLORS['success'],
            hover_color="#059669", text_color="#FFFFFF"
        )

        # 显示训练结果
        if is_clf:
            acc = self.metrics.get('Accuracy', 0)
            f1 = self.metrics.get('F1', 0)
            result_msg = f"训练完成！\nAccuracy = {acc:.4f}\nF1-Score = {f1:.4f}"
        else:
            result_msg = f"训练完成！\nR² = {self.metrics['R2']:.4f}"
        if hasattr(self, '_convergence_warning') and self._convergence_warning:
            result_msg += f"\n\n⚠️ 收敛警告:\n{self._convergence_warning}\n建议增加迭代次数或检查特征缩放"
        self._show_info(result_msg)
        self._training_in_progress = False

    def _reset(self, keep_ts_cards=False):
        self._ts_last_window = None
        if not keep_ts_cards:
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

    # ─── 高复杂度算法限制 (Pitfall 2) ───
    MEMORY_HEAVY_ALGOS = {
        'clustering:层次聚类': '层次聚类',
        'clustering:谱聚类': '谱聚类',
        'dimensionality_reduction:t-SNE': 't-SNE',
    }
    MAX_ROWS_HEAVY = 10000

    def _collect_params(self):
        """从当前 param_widgets 收集参数字典（线程安全，共用）"""
        params = {}

        if '_global_iter' in self.param_widgets and '_global_iter_param' in self.param_widgets:
            iter_value = int(self.param_widgets['_global_iter'].get())
            iter_param_name = self.param_widgets['_global_iter_param']
            params[iter_param_name] = iter_value

        if '_neuron_entries' in self.param_widgets:
            neuron_values = []
            for entry in self.param_widgets['_neuron_entries']:
                try:
                    raw = entry.get().strip()
                    # 先尝试直接整数解析（干净输入通道），失败则正则兜底
                    if raw.isdigit():
                        val = int(raw)
                    else:
                        import re as _re
                        nums = _re.findall(r'\d+', raw)
                        val = int(nums[0]) if nums else 64
                    if val < 1:
                        val = 64
                    neuron_values.append(val)
                except Exception:
                    neuron_values.append(64)
            params['hidden_layers'] = ','.join(str(v) for v in neuron_values)

        algo_cfg = ALGO_CONFIGS.get(self.current_algo_key, {}).get('params', {})

        for name, w in self.param_widgets.items():
            if name.startswith('_'):
                continue
            val = w.get()
            param_cfg = algo_cfg.get(name, {})
            param_type = param_cfg.get('type', '')

            if param_type in ('int', 'slider') and isinstance(param_cfg.get('default'), int):
                try:
                    params[name] = int(float(val))
                except Exception:
                    params[name] = param_cfg.get('default', 0)
            elif param_type == 'float' or (param_type == 'slider' and isinstance(param_cfg.get('default'), float)):
                try:
                    params[name] = float(val)
                except Exception:
                    params[name] = param_cfg.get('default', 0.0)
            elif param_type == 'boolean':
                if isinstance(val, bool):
                    params[name] = val
                elif isinstance(val, str):
                    params[name] = val.lower() in ('true', 'yes', '1')
                else:
                    params[name] = bool(val)
            elif param_type == 'select':
                params[name] = self._parse_param_value(val)
            elif param_type == 'entry':
                params[name] = val
            else:
                params[name] = val

        return params

    def _cluster_thread(self, params):
        """后台聚类分析线程"""
        try:
            X = self.data_handler.data[self.input_features].values.astype(np.float64)

            # Pitfall 2: 数据量守卫
            if self.current_algo_key in self.MEMORY_HEAVY_ALGOS and len(X) > self.MAX_ROWS_HEAVY:
                algo_label = self.MEMORY_HEAVY_ALGOS[self.current_algo_key]
                self.root.after(0, lambda: self._show_error(
                    f"{algo_label} 算法的复杂度为 O(N²)，当前数据 {len(X)} 行"
                    f"超出推荐上限 {self.MAX_ROWS_HEAVY} 行。\n\n"
                    f"建议: 1.数据降采样 2.改用 K均值聚类 / PCA"
                ))
                self.root.after(0, self._reset)
                self.root.after(0, self._clear_training_flag)
                return

            self.root.after(0, lambda: self.progress.set(0.3))
            algo_display = self.current_algo_key.split(':', 1)[-1]
            self.root.after(0, lambda: self._set_progress_text(
                f"正在执行 {algo_display} 聚类分析..."))

            self.cluster_handler.create_model(self.current_algo_key, params)
            labels = self.cluster_handler.fit(X)

            self.root.after(0, lambda: self.progress.set(0.7))
            self.root.after(0, lambda: self._set_progress_text(
                "正在计算聚类质量指标..."))

            metrics = self.cluster_handler.evaluate(X)
            self.cluster_metrics = metrics

            self.root.after(0, lambda: self.progress.set(1.0))
            self.root.after(0, lambda: self._finish_cluster(metrics))

        except TrainingCancelled:
            self.root.after(0, lambda: self.progress.set(0))
            self.root.after(0, self._reset)
            self.root.after(0, self._clear_training_flag)
        except ValueError as e:
            self.root.after(0, lambda en=str(e): self._show_error(
                f"数据格式错误: {en}", en))
            self.root.after(0, self._reset)
            self.root.after(0, self._clear_training_flag)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.root.after(0, lambda en=str(e): self._show_error(
                f"聚类分析失败: {en}", en))
            self.root.after(0, self._reset)
            self.root.after(0, self._clear_training_flag)

    def _dim_reduction_thread(self, params):
        """后台降维分析线程"""
        try:
            X = self.data_handler.data[self.input_features].values.astype(np.float64)

            if self.current_algo_key in self.MEMORY_HEAVY_ALGOS and len(X) > self.MAX_ROWS_HEAVY:
                algo_label = self.MEMORY_HEAVY_ALGOS[self.current_algo_key]
                self.root.after(0, lambda: self._show_error(
                    f"{algo_label} 算法的复杂度为 O(N²)，当前数据 {len(X)} 行"
                    f"超出推荐上限 {self.MAX_ROWS_HEAVY} 行。\n\n"
                    f"建议: 1.数据降采样 2.改用 PCA"
                ))
                self.root.after(0, self._reset)
                self.root.after(0, self._clear_training_flag)
                return

            self.root.after(0, lambda: self.progress.set(0.3))
            algo_display = self.current_algo_key.split(':', 1)[-1]
            self.root.after(0, lambda: self._set_progress_text(
                f"正在执行 {algo_display} 降维分析..."))

            self.dim_reduction_handler.create_model(self.current_algo_key, params)
            embedding = self.dim_reduction_handler.fit_transform(X)

            self.root.after(0, lambda: self.progress.set(0.7))

            variance_info = self.dim_reduction_handler.get_explained_variance()

            self.root.after(0, lambda: self.progress.set(1.0))
            self.root.after(0, lambda: self._finish_dim_reduction(embedding, variance_info))

        except TrainingCancelled:
            self.root.after(0, lambda: self.progress.set(0))
            self.root.after(0, self._reset)
            self.root.after(0, self._clear_training_flag)
        except ValueError as e:
            self.root.after(0, lambda en=str(e): self._show_error(
                f"数据格式错误: {en}", en))
            self.root.after(0, self._reset)
            self.root.after(0, self._clear_training_flag)
        except Exception as e:
            import traceback
            traceback.print_exc()
            self.root.after(0, lambda en=str(e): self._show_error(
                f"降维分析失败: {en}", en))
            self.root.after(0, self._reset)
            self.root.after(0, self._clear_training_flag)

    def _finish_cluster(self, metrics):
        """聚类分析完成（Pitfall 3: 主线程执行）"""
        self.progress.set(1.0)

        # 显示指标
        self.cluster_count_card.set_value(metrics['n_clusters'])
        if metrics.get('silhouette') is not None:
            self.silhouette_card.set_value(metrics['silhouette'])
        else:
            self.silhouette_card.set_value(0)
        if metrics.get('db_index') is not None:
            self.db_card.set_value(metrics['db_index'])
        else:
            self.db_card.set_value(0)

        algo_name = self.cluster_handler.model_name
        self.algo_tag.configure(
            text=f"({algo_name} · 聚类 · {metrics['n_clusters']}簇)",
            text_color=COLORS['primary']
        )

        # 直推式算法：禁用推理和保存 (Pitfall 5)
        if algo_name in ClusterHandler.TRANSUDUCTIVE:
            self.inference_btn.configure(state="disabled",
                                         fg_color="#F3F4F6", text_color=COLORS['hint'])
            msg = (f"聚类分析完成！\n簇数: {metrics['n_clusters']}\n\n"
                   f"⚠️ {algo_name} 是直推式算法，不支持对新数据推理或保存模型。")
        else:
            self.inference_btn.configure(
                state="normal", fg_color=COLORS['success'],
                hover_color="#059669", text_color="#FFFFFF"
            )
            msg = f"聚类分析完成！\n簇数: {metrics['n_clusters']}"

        if metrics.get('n_clusters', 0) == 0:
            msg += "\n\n⚠ 未发现有效簇（所有样本被标记为噪声）。请调大 eps 或调小 min_samples。"
        if metrics.get('silhouette') is not None:
            msg += f"\n轮廓系数: {metrics['silhouette']:.4f}"
        if metrics.get('noise_points', 0) > 0:
            msg += f"\n噪声点: {metrics['noise_points']}"

        self._show_info(msg)
        self._reset()
        self._clear_training_flag()

    def _finish_dim_reduction(self, embedding, variance_info):
        """降维分析完成（Pitfall 3: 主线程执行）"""
        self.progress.set(1.0)

        n_components = embedding.shape[1]
        self.components_card.set_value(n_components)
        if variance_info:
            self.variance_card.set_value(variance_info['total'])
        else:
            self.variance_card.set_value(0)

        algo_name = self.dim_reduction_handler.model_name
        self.algo_tag.configure(
            text=f"({algo_name} · 降维 · {n_components}维)",
            text_color=COLORS['primary']
        )

        # 直推式算法 (Pitfall 5)
        if algo_name in ('t-SNE',):
            self.inference_btn.configure(state="disabled")
            msg = (f"降维分析完成！\n目标维度: {n_components}\n\n"
                   f"⚠️ {algo_name} 是直推式算法，不支持对新数据降维或保存模型。")
        else:
            self.inference_btn.configure(
                state="normal", fg_color=COLORS['success'],
                hover_color="#059669", text_color="#FFFFFF"
            )
            msg = f"降维分析完成！\n目标维度: {n_components}"
        if variance_info:
            msg += f"\n总解释方差比: {variance_info['total']:.4f}"

        self._show_info(msg)
        self._reset()
        self._clear_training_flag()

    def _clear_training_flag(self):
        """清除训练进行标志（在 _reset 之后由 after 回调）"""
        self._training_in_progress = False

    def _save_model(self):
        handler = self._active_handler
        if handler is None or not handler.is_trained:
            self._show_error("模型未训练！")
            return
        # 直推式算法不支持保存
        if isinstance(handler, (ClusterHandler, DimReductionHandler)):
            if handler.model_name in ClusterHandler.TRANSUDUCTIVE or handler.model_name in DimReductionHandler.TRANSUDUCTIVE:
                self._show_error(f"{handler.model_name} 是直推式算法，不支持保存模型。",
                           f"{handler.model_name} is a transductive algorithm; model saving is not supported.")
                return
        path = filedialog.asksaveasfilename(title="保存模型", defaultextension=".pkl", filetypes=[("模型", "*.pkl")])
        if path and handler.save_model(path, self.input_features, self.output_features):
            self._show_info("模型已保存！")

    def _load_model(self):
        path = filedialog.askopenfilename(title="加载模型", filetypes=[("模型", "*.pkl")])
        if not path:
            return
        if self.model_handler.load_model(path):
            self._active_handler = self.model_handler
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
        handler = self._active_handler
        if handler is None or not handler.is_trained:
            self._show_error("请先训练或加载模型！")
            return

        # 聚类推理走 predict（仅归纳式）
        if isinstance(handler, ClusterHandler):
            if not self.input_features:
                self._show_error("未找到输入特征。请先加载数据并选择特征。")
                return
            self._do_cluster_inference(handler)
            return

        # 降维推理走 transform（仅归纳式）
        if isinstance(handler, DimReductionHandler):
            if not self.input_features:
                self._show_error("未找到输入特征。请先加载数据并选择特征。")
                return
            self._do_dim_reduction_inference(handler)
            return

        # 监督学习推理
        mh = handler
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

    def _do_inference(self, input_feats, output_feats, handler=None):
        """模型推理对话框 — 卡片式输入参数区 + 滚动式逐行预测结果"""
        mh = handler or self.model_handler

        is_clf = getattr(mh, 'is_classification', False)
        type_str = "分类" if is_clf else ("聚类" if isinstance(mh, ClusterHandler)
                  else "降维" if isinstance(mh, DimReductionHandler) else "回归")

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

        # 计算智能默认填充值（整数列用众数，连续列用中位数，dropna 防 NaN 空值陷阱）
        defaults = {}
        if self.data_handler.data is not None:
            for feat in input_feats:
                if feat in self.data_handler.data.columns:
                    try:
                        col_data = self.data_handler.data[feat].dropna()
                        if len(col_data) == 0:
                            defaults[feat] = None
                            continue
                        if np.issubdtype(col_data.dtype, np.integer):
                            mode_vals = col_data.mode()
                            defaults[feat] = (float(mode_vals.iloc[0])
                                              if len(mode_vals) > 0
                                              else float(col_data.median()))
                        elif np.issubdtype(col_data.dtype, np.floating):
                            defaults[feat] = float(col_data.median())
                        else:
                            defaults[feat] = float(col_data.mean())
                    except Exception:
                        defaults[feat] = None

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

                feat_label = create_truncated_label(cell, feat_name, 20,
                             font=ctk.CTkFont("Microsoft YaHei", size=11, weight="bold"),
                             text_color=COLORS['text'],
                             anchor=tk.W, pady=(0, 3))

                entry = ctk.CTkEntry(cell, width=col_width, height=32, corner_radius=6,
                                     fg_color="#FFFFFF", border_color="#D1D5DB",
                                     text_color=COLORS['text'],
                                     font=ctk.CTkFont("Microsoft YaHei", size=12),
                                     placeholder_text="输入值...")
                entry.pack()

                if feat_name in defaults and defaults[feat_name] is not None:
                    val = defaults[feat_name]
                    # 整数特征显示为整数，避免 "0.0000" 等反直觉值
                    col_data = self.data_handler.data[feat_name]
                    if np.issubdtype(col_data.dtype, np.integer):
                        entry.insert(0, str(int(round(val))))
                    else:
                        entry.insert(0, f"{val:.4f}")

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

                # 根据 handler 类型选择推理方式
                if isinstance(mh, DimReductionHandler):
                    preds = mh.transform(X_input)
                else:
                    preds = mh.predict(X_input)

                # 根据实际预测结果确定输出个数
                if preds.ndim == 1:
                    n_actual = 1
                else:
                    n_actual = preds.shape[1]

                is_clf = getattr(mh, 'is_classification', False)
                is_cluster = isinstance(mh, ClusterHandler)

                # 重建结果行（匹配实际输出个数）
                _build_result_rows(n_actual, output_feats, is_clf=is_clf)

                status_label.configure(
                    text="预测完成",
                    text_color=COLORS['success'])

                if is_clf:
                    proba = mh.predict_proba(X_input) if hasattr(mh, 'predict_proba') else None
                    for i, (_, name_lbl, value_lbl) in enumerate(result_rows):
                        cls_val = int(preds[0]) if preds.ndim == 1 else int(preds[0][i])
                        value_lbl.configure(
                            text=f"{cls_val}",
                            text_color=COLORS['primary'])
                    proba_lbl = proba_label_ref[0]
                    if proba_lbl is not None and proba is not None and proba.shape[0] == 1:
                        proba_lbl.configure(
                            text=f"置信度: {float(np.max(proba)):.4f}")
                    elif proba_lbl is not None and proba is None:
                        proba_lbl.configure(
                            text="置信度: 不可用 (该模型不支持概率估计)")
                elif is_cluster:
                    for i, (_, name_lbl, value_lbl) in enumerate(result_rows):
                        lbl_val = int(preds[0]) if preds.ndim == 1 else int(preds[0][i])
                        label_text = f"簇 {lbl_val}" if lbl_val >= 0 else f"噪声点 ({lbl_val})"
                        value_lbl.configure(
                            text=label_text,
                            text_color=COLORS['primary'])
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

    def _do_cluster_inference(self, handler):
        """聚类推理：对新数据预测簇标签"""
        self._do_inference(self.input_features, [], handler=handler)

    def _do_dim_reduction_inference(self, handler):
        """降维推理：对新数据执行降维变换"""
        self._do_inference(self.input_features, [], handler=handler)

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

        # ── Window sizing (Pitfall fix: 允许宽窗口+水平滚动) ──
        col_w = 130   # per feature column
        label_w = 80  # time-label column
        table_w = label_w + n_in * col_w + 40
        screen_w = self.root.winfo_screenwidth()
        win_w = max(520, min(table_w + 50, int(screen_w * 0.85)))
        self._center_popup(popup := ctk.CTkToplevel(self.root), win_w, 520)
        popup.title(f"时序预测 - {mh.model_name}")
        popup.resizable(True, True)  # 允许resize以应对超宽表格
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

        # ── Matrix table with horizontal+vertical scroll (Canvas wrapper) ──
        scroll_h = min(260, lag_window * 40 + 36)
        table_outer = ctk.CTkFrame(popup, fg_color="transparent")
        table_outer.pack(fill=tk.BOTH, expand=True, padx=24, pady=(8, 0))

        # Canvas + 水平滚动条 + 垂直滚动条
        canvas = tk.Canvas(table_outer, bg="#F8F9FA", highlightthickness=0, height=scroll_h)
        h_scroll = tk.Scrollbar(table_outer, orient=tk.HORIZONTAL, command=canvas.xview)
        v_scroll = tk.Scrollbar(table_outer, orient=tk.VERTICAL, command=canvas.yview)
        canvas.configure(xscrollcommand=h_scroll.set, yscrollcommand=v_scroll.set)

        canvas.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        h_scroll.pack(side=tk.BOTTOM, fill=tk.X)

        # 表格内容 frame (放在 Canvas 内)
        table_inner = ctk.CTkFrame(canvas, fg_color="#F8F9FA", corner_radius=10)
        canvas_window = canvas.create_window((0, 0), window=table_inner, anchor=tk.NW)
        # 绑定配置更新滚动区域
        def _configure_table(event):
            canvas.configure(scrollregion=canvas.bbox("all"))
            canvas.itemconfig(canvas_window, width=event.width)
        canvas.bind('<Configure>', _configure_table)

        # Header row
        header = ctk.CTkFrame(table_inner, fg_color="transparent")
        header.pack(fill=tk.X, pady=(4, 6), padx=8)

        ctk.CTkLabel(header, text="时间步", width=label_w, anchor="w",
                     font=ctk.CTkFont("Microsoft YaHei", size=12, weight="bold"),
                     text_color=COLORS['title']).pack(side=tk.LEFT, padx=(4, 0))

        for fi, feat_name in enumerate(orig_input_feats):
            create_truncated_label(header, feat_name, 14,
                                   font=ctk.CTkFont("Microsoft YaHei", size=12, weight="bold"),
                                   text_color=COLORS['title'],
                                   label_width=col_w, anchor="w",
                                   side=tk.LEFT, padx=(8, 0))

        # Data rows (zebra-striping: 奇数行微灰底色，防止密集数字看串行)
        entries = {}
        for t in range(lag_window):
            row_bg = "#F3F4F6" if t % 2 == 1 else "transparent"
            row_frame = ctk.CTkFrame(table_inner, fg_color=row_bg)
            row_frame.pack(fill=tk.X, pady=1, padx=8)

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
        """显示信息弹窗（居中显示，保留标题栏，支持自动换行）"""
        popup = ctk.CTkToplevel(self.root)
        popup.title("提示")
        popup.resizable(False, False)

        popup.transient(self.root)
        popup.grab_set()

        # 固定宽度，文本自动换行
        width = 600
        wrap_width = width - 50  # 左右各留 25px 边距
        font = ctk.CTkFont("Microsoft YaHei", size=13)

        # 估算换行后的总行数（中文字符约 14px 宽）
        lines = msg.split('\n')
        total_wrapped_lines = 0
        for line in lines:
            if len(line) == 0:
                total_wrapped_lines += 1
            else:
                total_wrapped_lines += max(1, -(-len(line) * 14 // wrap_width))

        height = max(150, 100 + total_wrapped_lines * 28)

        self._center_popup(popup, width, height)

        ctk.CTkLabel(popup, text=msg, font=font, text_color=COLORS['text'],
                     wraplength=wrap_width, justify="left"
                     ).pack(pady=25, padx=25, expand=True)

        ctk.CTkButton(popup, text="确定", width=120, height=36,
                      fg_color=COLORS['primary'], hover_color="#005BB7",
                      font=ctk.CTkFont("Microsoft YaHei", size=13),
                      corner_radius=8,
                      command=popup.destroy).pack(pady=15)

    # ─── 错误信息双语映射 ───
    ERROR_I18N = {
        "请先上传数据！":
            "Please upload a dataset first.",
        "请选择输入特征！":
            "Please select input features (X).",
        "请选择输出目标(Y)！":
            "Please select output targets (Y).",
        "模型未训练！":
            "The model has not been trained yet.",
        "请先训练或加载模型！":
            "Please train or load a model first.",
        "未找到输入特征。请先加载数据并选择特征。":
            "Input features not found. Please load data and select features.",
        "未找到输入特征名。请确保模型保存时包含了特征信息，或先加载数据并选择特征。":
            "Feature names not found. Ensure the model was saved with feature info, or load data and select features first.",
        "数据格式错误":
            "Data format error",
        "训练失败":
            "Training failed",
        "聚类分析失败":
            "Clustering failed",
        "降维分析失败":
            "Dimensionality reduction failed",
        "重新编码失败":
            "Re-encoding failed",
        "加载失败":
            "Loading failed",
        "模型未训练":
            "Model not trained",
    }

    @staticmethod
    def _bilingual(cn_msg, en_msg=None):
        """生成中英双语错误信息"""
        en = en_msg or MLTrainingApp.ERROR_I18N.get(cn_msg, "")
        if en:
            return f"[EN] {en}\n\n[中文] {cn_msg}"
        return cn_msg

    def _show_error(self, msg, en_msg=None):
        """显示错误弹窗（中英双语，居中显示，支持自动换行）"""
        popup = ctk.CTkToplevel(self.root)
        popup.title("Error / 错误")
        popup.resizable(False, False)

        popup.transient(self.root)
        popup.grab_set()

        bilingual = self._bilingual(msg, en_msg)

        width = 620
        wrap_width = width - 50
        font = ctk.CTkFont("Microsoft YaHei", size=13)

        lines = bilingual.split('\n')
        total_wrapped_lines = 0
        for line in lines:
            if len(line) == 0:
                total_wrapped_lines += 1
            else:
                total_wrapped_lines += max(1, -(-len(line) * 14 // wrap_width))

        height = max(160, 110 + total_wrapped_lines * 28)

        self._center_popup(popup, width, height)

        # [EN] 行用灰色，[中文] 行用红色
        ctk.CTkLabel(popup, text=bilingual, font=font, text_color=COLORS['text'],
                     wraplength=wrap_width, justify="left"
                     ).pack(pady=(25, 5), padx=25, expand=True)

        ctk.CTkButton(popup, text="确定 / OK", width=120, height=36,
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