# ML Model Lab — 完整 UI 设计规范 v2.0

> 所有尺寸精确到 px，字体指定 family / size / weight / color，布局标注 weight 比例或像素值。

---

## 1. 全局色彩系统

### 1.1 主题色 (COLORS dict, app.py:39-49)

| 令牌 | 色值 | 语义 | 使用场景 |
|------|------|------|----------|
| `title` | `#2D3436` | 深灰标题 | 所有标题文字、卡片标题 |
| `text` | `#374151` | 正文灰 | 参数值、特征名、输入框文字 |
| `hint` | `#6B7280` | 提示灰 | 禁用文字、占位提示、说明文字（WCAG AA 通过） |
| `primary` | `#007AFF` | 科技蓝 | 主按钮、选中态、进度条、链接 |
| `success` | `#10B981` | 成功绿 | 推理启用按钮、R²≥0.8、Y 复选框 |
| `warning` | `#F59E0B` | 警告橙 | R²<0.6、锁定横幅、收敛警告 |
| `card_bg` | `#F3F4F6` | 卡片底灰 | 指标卡片外层、参数卡片、按钮浅色底 |
| `selected_input` | `#EEF2FF` | 淡蓝 | X 选中行背景 |
| `selected_output` | `#ECFDF5` | 淡绿 | Y 选中行背景 |

### 1.2 非令牌色（硬编码色值）

| 色值 | 使用场景 |
|------|----------|
| `#F0F2F5` | 主窗口背景、主内容区背景 |
| `#FFFFFF` | 导航栏、面板、输入框底、表格背景、卡片内层 |
| `#F9FAFB` | 特征列表 ScrollableFrame 背景 |
| `#F8F9FA` | TS 推理表格 Canvas 背景 |
| `#E5E7EB` | 分隔线、滑块底色、进度条底色、输入框底色、表格表头 |
| `#D1D5DB` | 输入框/下拉框边框、button_color |
| `#005BB7` | 蓝色按钮 hover（primary 加深） |
| `#059669` | 绿色按钮 hover（success 加深） |
| `#EF4444` | 取消按钮背景、错误状态文字 |
| `#DC2626` | 取消按钮 hover |
| `#9CA3AF` | 训练中按钮前景色（lock 状态） |
| `#E0E7FF` | 特征行 X+Y 双选混合高亮 |
| `#3730A3` | 特征行 X+Y 双选文字色（深紫） |
| `#FFFFE0` | ToolTip 背景（浅黄） |

---

## 2. 字体系统

**字族**: `Microsoft YaHei`（全局统一，matplotlib 同步配置）  
**字体规格标记**: `(size, weight)` — 例 `(20, bold)` 表示 size=20, weight=bold

### 2.1 标题体系

| 级别 | 规格 | 色值 | 使用位置 |
|------|------|------|----------|
| H0 | `(20, bold)` | `#2D3436` | 应用名 "ML Model Lab" |
| H1 | `(18, bold)` | `#2D3436` | 左侧面板标题 "特征选择池" |
| H2 | `(16, bold)` | `#2D3436` | "性能看板"、推理弹窗标题行 |
| H3 | `(15, bold)` | `#2D3436` | "任务类别" |
| H4 | `(14, bold)` | `#2D3436` | "参数配置"、"预测结果"、"输入参数"、algo_tag（训练后变蓝） |
| H5 | `(13, bold)` | `#2D3436` / `#374151` / `#6B7280` | 表头、按钮文字、状态栏、特征名（选中时变色） |
| H6 | `(12, bold)` | `#2D3436` / `#007AFF` | 参数标签、TS 开关、锁定横幅、"测试集:"、TS 参数标题 |

### 2.2 正文 / 辅助文字

| 级别 | 规格 | 色值 | 使用位置 |
|------|------|------|----------|
| B1 | `(22, bold)` | `#6B7280`(初始)→`#10B981`/`#007AFF`/`#F59E0B`(有值) | 指标卡片数值 |
| B2 | `(14, bold)` | `#6B7280`(初始)→`#007AFF`(有值) | 推理结果行值 |
| B3 | `(13, bold)` | `#6B7280` / `#374151` | 状态标签 / 特征名(未选中) |
| B4 | `(13, normal)` | `#374151` | 特征名(未选中 normal) — 选中时加粗变色 |
| C1 | `(12, bold)` | multiple | 参数标签 `#2D3436`、迭代滑块值、TS 参数标题 `#007AFF` |
| C2 | `(12, normal)` | `#6B7280` / `#374151` | 说明文字、"无迭代参数"提示、迭代值标签、TS 滑块值标签 |
| D1 | `(11, bold)` | `#374151` / `#9CA3AF` / `#F59E0B` | 推理标签、推理状态、打乱数据复选框、指标卡片标题、神经元警告 |
| D2 | `(11, normal)` | `#6B7280` | 推理信息文字、推理输入框 placeholder |
| E1 | `(10, normal)` | `#6B7280` | 频率重采样提示 "填补缺失日期，防滞后错位" |
| E2 | `(10, normal)` | `#FFFFE0` bg | ToolTip 文字 |

### 2.3 推理弹窗专用字体

| 位置 | 规格 | 色值 |
|------|------|------|
| 特征名标签 (输入区) | `(11, bold)` | `#374151` |
| 输入框 | `(12, normal)` | `#374151` |
| 输出名标签 (结果区) | `(12, bold)` | `#374151` |
| 预测值标签 | `(14, bold)` | `#6B7280`(默认)→`#007AFF`(有值) |
| 置信度标签 | `(11, normal)` | `#374151` |
| TS 时间步标签 | `(12, bold/normal)` | `#007AFF`(t)/`#374151`(t-N) |
| TS 列名标签 | `(12, bold)` | `#2D3436` |
| TS 输入框 | `(11, normal)` | `#374151` |

---

## 3. 圆角系统

| Level | r | 使用位置 |
|-------|---|----------|
| 0 | `0` | 导航栏（顶天立地） |
| 1 | `2` | 进度条 |
| 2 | `3` | 复选框 |
| 3 | `4` | FeatureRow、Slider+Entry 联动输入框 |
| 4 | `5` | 参数滑块、参数下拉框、参数输入框、神经元输入框、TS 表格输入框 |
| 5 | `6` | 特征列表、测试集/日期/频率下拉框、锁定横幅、推理输入框/结果行、信息弹窗按钮 |
| 6 | `8` | 按钮(除取消)、类别/算法下拉框、参数卡片、指标卡片、推理卡片 |
| 7 | `10` | 取消按钮、TS 表格容器 |
| 8 | `12` | 左右面板 |

---

## 4. 主窗口架构

```
┌──────────────────────────────────────────────────────────┐
│ [Navbar]  高度: 60px, fg=#FFFFFF, corner_radius=0       │
│   左侧: logo + | + [上传] [预览] [加载] [推理] [保存]    │
│   右侧: status_label                                     │
├──────────────────────┬───────────────────────────────────┤
│ 左面板  weight=4     │ 右面板  weight=6                  │
│ (40%)                │ (60%)                             │
│ padx=(0,20) 间距     │                                   │
│                      │ ┌──────────────────────────────┐  │
│ ┌──────────────────┐ │ │ 配置区  row=0  weight=1      │  │
│ │ 特征选择池       │ │ │   类别选择 → 算法选择         │  │
│ │ 标题 (18,bold)   │ │ │   TS开关 + 锁定横幅           │  │
│ │ 表头 特征名|X|Y  │ │ │   参数配置卡 (expand)         │  │
│ │                  │ │ ├──────────────────────────────┤  │
│ │ ScrollableList   │ │ │ 训练控制栏  row=1  h=56      │  │
│ │ (expand)         │ │ │   测试集|打乱|取消|[训练]     │  │
│ │                  │ │ │   进度条 h=3                  │  │
│ │ 状态统计         │ │ ├──────────────────────────────┤  │
│ └──────────────────┘ │ │ 性能看板  row=2  贴底         │  │
│                      │ │   标题(16,bold) + algo_tag    │  │
│                      │ │   指标卡片行 × 4组            │  │
│                      │ │   说明文字                    │  │
│                      │ └──────────────────────────────┘  │
└──────────────────────┴───────────────────────────────────┘

窗口: 1100×750, fg_color=#F0F2F5, appearance_mode="light"
主容器 main: fg=#F0F2F5, fill=BOTH, expand=True, padx=20, pady=20
  grid: col0 weight=4, col1 weight=6, row0 weight=1
```

---

## 5. 导航栏（Navbar）规格

| 属性 | 值 |
|------|-----|
| fg_color | `#FFFFFF` |
| height | `60` |
| corner_radius | `0` |
| pack | `fill=tk.X, side=TOP` |
| pack_propagate | `False` |

### 5.1 组件清单（从左到右）

| # | 组件 | 类型 | w | h | r | font | fg | hover | text_clr | pack |
|---|------|------|---|---|---|------|-----|-------|----------|------|
| 1 | "ML Model Lab" | CTkLabel | — | — | — | (20,bold) | — | — | `#2D3436` | `side=LEFT, padx=20` |
| 2 | 分隔线 | CTkFrame | 2 | 30 | 0 | — | `#E5E7EB` | — | — | `side=LEFT, padx=10` |
| 3 | 上传数据 | CTkButton | 100 | 36 | 8 | (12,bold) | `#007AFF` | `#005BB7` | `#FFFFFF` | `side=LEFT, padx=8, pady=12` |
| 4 | 预览数据 | CTkButton | 90 | 36 | 8 | (11) | `#F3F4F6` | `#E5E7EB` | `#374151` | `side=LEFT, padx=4, pady=12` |
| 5 | 加载模型 | CTkButton | 90 | 36 | 8 | (11) | `#F3F4F6` | `#E5E7EB` | `#374151` | `side=LEFT, padx=4, pady=12` |
| 6 | 模型推理 | CTkButton | 90 | 36 | 8 | (11) | 见下表 | 见下表 | 见下表 | `side=LEFT, padx=4, pady=12` |
| 7 | 保存模型 | CTkButton | 90 | 36 | 8 | (11) | `#F3F4F6` | `#E5E7EB` | `#374151` | `side=LEFT, padx=4, pady=12` |
| 8 | 状态文字 | CTkLabel | — | — | — | (13,bold) | — | — | `#6B7280`(默认)/`#10B981`(加载)/`#007AFF`(训练中)/`#F59E0B`(取消中) | `side=RIGHT, padx=20` |

### 5.2 推理按钮状态表

| 状态 | fg_color | hover_color | text_color | state |
|------|----------|-------------|------------|-------|
| 禁用（未训练/直推式） | `#F3F4F6` | `#E5E7EB` | `#6B7280` | disabled |
| 启用（训练完成） | `#10B981` | `#059669` | `#FFFFFF` | normal |

---

## 6. 左侧面板 — 特征选择池

面板: fg=`#FFFFFF`, corner_radius=`12`  
内部 feature frame: fg=`#FFFFFF`, padx=`20`, pady=`20`, fill=`BOTH`, expand=`True`

### 6.1 标签与表头

| 组件 | w | font | text_color | pack / grid |
|------|------|------|------------|-------------|
| "特征选择池" | — | (18,bold) | `#2D3436` | `anchor=W, padx=10, pady=(10,6)` |
| 表头行 frame | — | — | — | `fill=X, padx=(10,46), pady=(0,4)` |
| ├ "特征名称" | 200px | (13,bold) | `#2D3436` | `side=LEFT, padx=(8,0)` |
| ├ "X" | 20px | (13,bold) | `#2D3436` | `side=LEFT, padx=(0,8), anchor=CENTER` |
| └ "Y" | 20px | (13,bold) | `#2D3436` | `side=LEFT, anchor=CENTER` |

`padx=(10, 46)` 右侧多出 46px 补偿：滚动条宽度约 16px + 内容偏移 30px。

### 6.2 列表容器

| 属性 | 值 |
|------|-----|
| 类型 | `CTkScrollableFrame` |
| fg_color | `#F9FAFB` |
| corner_radius | `6` |
| pack | `fill=BOTH, expand=True, padx=10, pady=8` |

### 6.3 FeatureRow 行规格

| 属性 | 值 |
|------|-----|
| fg_color | `transparent`（默认） |
| corner_radius | `4` |
| name_label | w=200, (13), `#374151` |
| 截断规则 | >24 字符 → `[:24] + ".."`，截断时绑定 `ToolTip`（400ms 延迟，`#FFFFE0` 背景） |
| 右侧容器 padx | `(0, 16)` 预留滚动条 |

**复选框**:

| 属性 | X | Y |
|------|---|---|
| tcl_var | `tk.BooleanVar` | `tk.BooleanVar` |
| w × cb_size | 20, 16×16 | 20, 16×16 |
| fg_color | `#007AFF` | `#10B981` |
| hover | `#005BB7` | `#059669` |
| border | `#D1D5DB` | `#D1D5DB` |
| r | 3 | 3 |
| pack | `side=LEFT, padx=(0,8)` | `side=LEFT`（仅 show_output=True） |

**选中态样式表（双重视觉反馈：背景色 + 文字颜色/字重）**:

| 选中状态 | 行背景色 | 文字色 | 文字 weight |
|----------|----------|--------|-------------|
| X+Y 双选 | `#E0E7FF` | `#3730A3` | bold |
| 仅 X | `#EEF2FF` | `#007AFF` | bold |
| 仅 Y | `#ECFDF5` | `#10B981` | bold |
| 未选 | `transparent` | `#374151` | normal |

### 6.4 底部统计行

| 属性 | 值 |
|------|-----|
| 内容 | `"已选择: {n}个输入, {m}个输出"`（无监督模式改为 `"{n}个特征 | 无监督模式无需选择Y列"`） |
| font | (12,bold) |
| color | `#374151` |
| pack | `anchor=W, padx=10, pady=(6,12)` |

---

## 7. 右侧面板 — 三行 Grid

面板: fg=`#FFFFFF`, corner_radius=`12`

| 行 | 配置 | 内容 |
|----|------|------|
| row=0 | `weight=1`（填充） | 算法配置区 |
| row=1 | `height=56`（固定） | 训练控制栏 |
| row=2 | 贴底 | 性能看板 |

列: `weight=1`。

---

### 7.1 算法配置区（row=0）

父容器: `top_frame`, fg=`#FFFFFF`, `padx=20, pady=(20,0)`

#### 7.1.1 任务类别选择行

```
"任务类别" (15,bold) #2D3436
├── 类别下拉框: w=100, h=34, r=8, (12)
│   fg=#007AFF, btn=#005BB7, dropdown=#FFFFFF
│   values=["分类算子","回归算子","聚类算子","降维算子"]
│   默认="回归算子"(index 1)
└── 行容器 cat_row: fill=X, pady=(0,8)
```

#### 7.1.2 算法选择行

```
"算法选择" w=60, (12,bold), #2D3436, anchor=W
├── 算法下拉框: w=200, h=34, r=8, (12)
│   fg=#007AFF, btn=#005BB7, dropdown=#FFFFFF
│   values=[], 由 _on_category_change 动态填充
└── 行容器 algo_row: fill=X, pady=(0,12)
```

#### 7.1.3 时间序列开关

| 属性 | 值 |
|------|-----|
| 类型 | `CTkSwitch` |
| 文字 | "时间序列预测模式" |
| font | (12,bold) |
| progress_color | `#007AFF` |
| 变量 | `ts_toggle_var = tk.BooleanVar(False)` |
| pack | `side=LEFT, padx=16`（仅 `category=='regression'`） |
| 显隐控制 | `_switch_task_mode` — 回归 pack，其他 pack_forget |

#### 7.1.4 锁定横幅（初始 pack_forget）

| 属性 | 值 |
|------|-----|
| 文字 | "⏳ 模型训练中，所有参数已锁定不可修改" |
| font | (12,bold) |
| fg_color | `#F59E0B` |
| text_color | `#FFFFFF` |
| corner_radius | `6` |
| 显示时 pack | `fill=X, pady=(0,8)` |

#### 7.1.5 参数配置卡片

| 属性 | 值 |
|------|-----|
| 卡片 fg | `#F3F4F6` |
| corner_radius | `8` |
| 标题 "参数配置" | (14,bold), `#2D3436`, `padx=12, pady=(12,6)` |
| 滚动容器 | `CTkScrollableFrame`, fill=both, expand, `padx=12, pady=(0,12)` |

**全局迭代参数行**:

| 条件 | 组件 | 规格 |
|------|------|------|
| `ITER_MAPPING[key]` 存在 | 标签(iter_config['label']) | w=80, (12,bold), `#2D3436` |
| 存在 | CTkSlider | w=100, h=20, r=5, from_=50, to=500, default=200, fg=`#E5E7EB`, progress/btn=`#007AFF` |
| 存在 | 值标签 | w=40, (12), 动态更新 int |
| 不存在 | "迭代次数" 标签 | w=80, (12,bold), `#2D3436` |
| 不存在 | "此模型无迭代参数" | (12), `#6B7280` |

**神经网络专属（`is_neural_network=True`）**:

| 组件 | w | h | r | 其他 |
|------|---|---|---|------|
| "隐藏层数" 标签 | 80 | — | — | (12,bold), `#2D3436` |
| 层数滑块 | 100 | 20 | 5 | range 1–6, fg=`#E5E7EB` |
| 层数值标签 | 30 | — | — | (12) |
| "第N层神经元" 标签 | 80 | — | — | (12,bold), `#2D3436` |
| 神经元输入框 | 80 | 24 | 5 | fg=`#E5E7EB`, border=`#D1D5DB`, (12), `#374151` — **实时校验**: `<KeyRelease>` 检测，非纯正整数时 `border_color=#EF4444`（红色警示）；`_collect_params` 中 `isdigit()` 优先解析 + `re.findall(r'\d+')` 正则兜底 |
| 计算压力警告 | — | — | — | (11), `#F59E0B`, 总神经元 > 1000 显示 |

**算法特有参数行**: 每行 `fill=X, pady=3`，标签 w=80, (12,bold), `#2D3436`

| param_type | 控件 | w | h | r | 特殊 |
|------------|------|---|---|---|------|
| `float`/`int`（旧格式 `slider`）| CTkSlider | 100 | 20 | 5 | fg=`#E5E7EB`, progress/btn=`#007AFF` |
| — | CTkEntry (联动) | 55(float)/45(int) | 24 | 4 | fg=`#FFFFFF`, border=`#D1D5DB`, (11) |
| `select`（旧格式 `dropdown`）| CTkOptionMenu | 100 | 24 | 5 | fg=`#E5E7EB`, btn=`#D1D5DB` |
| `entry` | CTkEntry | 100 | 24 | 5 | fg=`#E5E7EB`, border=`#D1D5DB` |
| `boolean` | CTkOptionMenu | — | — | — | options=["True","False"] |

**浮点参数识别**: `['learning_rate', 'C', 'epsilon', 'alpha', 'ccp_alpha']` — Entry 显示 `.2f`，int 参数显示整数。

**Slider+Entry 联动机制**:
- `_slider_to_entry`: Slider 拖动 → 实时写入 Entry（`.2f` for float, int for int）
- `_entry_to_slider`: Entry `<Return>` / `<FocusOut>` → clamp 到 `[min, max]` → 更新 Slider
- **非法输入回滚**: 空字符串或无法 `float()` 解析的字符 → 自动回滚到当前 Slider 的合法值，防止组件假死
- `param_widgets[name]` = Entry（取值源），`param_widgets[f'_slider_{name}']` = Slider（锁定）

**TS 参数区**（仅回归 + `is_time_series=True` 时渲染在最底）:

| 组件 | w | h | r | 其他 |
|------|---|---|---|------|
| "时间序列参数" 分隔标题 | — | — | — | (12,bold), `#007AFF`, 分隔线 h=1, fg=`#E5E7EB` |
| "日期列" 标签 | 80 | — | — | (12,bold), `#2D3436` |
| 日期列下拉框 | 160 | 28 | 6 | fg=`#E5E7EB`, btn=`#D1D5DB` |
| "滞后窗口" 标签 | 80 | — | — | (12,bold), `#2D3436` |
| 滞后窗口滑块 | 100 | 20 | 5 | range 1–30, default=5 |
| 滞后窗口值 | 30 | — | — | (12) |
| "预测步长" 标签 | 80 | — | — | (12,bold), `#2D3436` |
| 预测步长滑块 | 100 | 20 | 5 | range 1–20, default=1 |
| 预测步长值 | 30 | — | — | (12) |
| "日期频率" 标签 | 80 | — | — | (12,bold), `#2D3436` |
| 频率下拉框 | 130 | 28 | 6 | values=["自动推断","秒(S)","分钟(T)","小时(H)","日(D)","工作日(B)","月(M)"] |
| 频率提示 | — | — | — | (10), `#6B7280`: "填补缺失日期，防滞后错位" |

---

### 7.2 训练控制栏（row=1, h=56）

外框: `ctrl_bar`, fg=`#FFFFFF`, h=56, `pack_propagate=False`, `sticky="ew"`, `padx=20`
内框: `ctrl_inner`, fg=`transparent`, `fill=X, padx=4, pady=8`

| 组件 | w | h | r | font | 颜色 | pack |
|------|---|---|---|------|------|------|
| "测试集:" | — | — | — | (12,bold) | `#2D3436` | `side=LEFT` |
| 测试比例 OptionMenu | 80 | 28 | 6 | — | fg=`#E5E7EB`, btn=`#D1D5DB` | `side=LEFT, padx=8` |
| "打乱数据" CheckBox | 20 | — | 3 | (11) | fg=`#007AFF`, hover=`#005BB7`, border=`#D1D5DB`, cb=16×16 | `side=LEFT, padx=8` |
| **取消按钮** | 80 | 36 | 10 | (13,bold) | fg=`#EF4444`, hover=`#DC2626`, 初始隐藏 | `side=RIGHT, padx=(0,8)` — **有条件显示** |
| **训练按钮** | 140 | 36 | 10 | (13,bold) | fg=`#007AFF`, hover=`#005BB7` | `side=RIGHT` |
| **进度条** | fill=X | 3 | 2 | — | fg=`#E5E7EB`, progress=`#007AFF` | `side=BOTTOM` |

**取消按钮显示条件**: 仅在预期耗时较长的操作中 pack，避免快速任务（KMeans/PCA 几百毫秒）按钮闪烁：
- `MEMORY_HEAVY_ALGOS` 成员（层次聚类/谱聚类/t-SNE）→ 始终显示
- `data_rows > 2000` → 显示
- `is_supervised`（监督学习）→ 显示
- 否则（小数据 + 快速算法）→ **不显示**

**训练按钮文字状态表**:

| 类别 | lock=False | lock=True |
|------|------------|-----------|
| 分类/回归 | "开始训练" | "训练中..." |
| 聚类 | "开始聚类" | "分析中..." |
| 降维 | "开始降维" | "分析中..." |

**按钮颜色状态**:

| 状态 | fg_color | hover_color |
|------|----------|-------------|
| 正常 | `#007AFF` | `#005BB7` |
| 锁定 | `#9CA3AF` | `#9CA3AF` |

---

### 7.3 性能看板区（row=2, 贴底）

标题行: `fill=X, pady=(0,10)`
- "性能看板": (16,bold), `#2D3436`, `side=LEFT`
- `algo_tag`: (14,bold), `#6B7280`(空)→`#007AFF`(运行后), `side=LEFT, padx=12`
  - 格式: `"(算法名 · 任务类型 · 额外信息)"`

#### ModernMetricsCard

| 属性 | 值 |
|------|-----|
| 外层 | fg=`#F3F4F6`, r=8, 120×80, pack_propagate=False |
| 内层 | fg=`#FFFFFF`, r=6, padx=3, pady=3 |
| 标题 | (11,bold), `#2D3436`, pady=(8,2) |
| 数值 | (22,bold), 初始 `"--"` `#6B7280`, 有值时着色 |

**数值颜色逻辑**:

| metric_type | 条件 | 色值 |
|-------------|------|------|
| `"r2"` | ≥0.8 | `#10B981` |
| `"r2"` | ≥0.6 | `#007AFF` |
| `"r2"` | <0.6 | `#F59E0B` |
| 其他 (silhouette, MAE, RMSE...) | — | `#007AFF` |

**动态标题切换**:

| 类别 | mae_card 标题 | rmse_card 标题 | rmse_card 值 |
|------|--------------|----------------|--------------|
| classification | "Accuracy" | "--" | 0 |
| regression | "MAE" | "RMSE" | 正常 |

#### 指标卡片行布局

每行 `fill=X, pady=(0,4)`，三列 `expand=True`，间距 `padx=10` 或 `(0,10)` / `(10,0)` 首尾。

**第1行（监督学习，始终可见子行但类别控制显隐）**:

| 位置 | 名称 | 标题 | metric_type |
|------|------|------|-------------|
| 左 | `r2_card` | "R²" | `"r2"` |
| 中 | `mae_card` | "MAE"（动态） | neutral |
| 右 | `rmse_card` | "RMSE"（动态） | neutral |

**第2行（TS，仅回归+含TS指标时显示）**:

| 左 | `mape_card` | "MAPE (%)" |
| 右 | `smape_card` | "SMAPE (%)" |

**第3行（聚类，仅聚类类别显示）**:

| 左 | `silhouette_card` | "轮廓系数" |
| 中 | `db_card` | "DB指数" |
| 右 | `cluster_count_card` | "簇数" |

**第4行（降维，仅降维类别显示）**:

| 左 | `variance_card` | "解释方差比" |
| 右 | `components_card` | "目标维度" |

#### 切换逻辑（`_switch_metrics_panel`）

1. 隐藏所有 4 组卡片行
2. 按当前 `category_key` 显示对应行
3. 同步更新 mae/rmse 标题
4. 重置 `algo_tag` 为空

#### 底部说明文字

`"训练完成后，指标将自动更新"`, (12), `#6B7280`, `anchor=W`

---

## 8. 弹窗体系

### 8.1 通用属性

| 属性 | 值 |
|------|-----|
| 类型 | `CTkToplevel` |
| resizable | False（*TS 推理除外*） |
| transient | `self.root`（模态子窗口） |
| grab_set | True |
| 居中 | `_center_popup` 基于主窗口中心计算 |

### 8.2 数据预览弹窗

| 属性 | 值 |
|------|-----|
| geometry | 900×500 |
| 标题 | "数据预览" |
| title label | (13,bold), `#2D3436`, `pady=10` |
| 表格容器 | fg=`#FFFFFF`, r=8, fill=both, expand, `padx=15, pady=10` |
| Treeview style | "Preview.Treeview": bg=`#FFFFFF`, fg=`#374151`, rowheight=28 |
| Heading style | bg=`#E5E7EB`, fg=`#2D3436`, (10,bold), rowheight=32 |
| 选中行 | bg=`#EEF2FF` |
| 列宽算法 | `min(max(name_len, data_max_len)*10 + 20, 50, 300)` |
| 关闭按钮 | 80×30, r=8, (12,bold), fg=`#007AFF`, hover=`#005BB7` |

### 8.3 常规推理弹窗（`_do_inference`）

| 属性 | 值 |
|------|-----|
| title | `"模型推理 - {model_name}"` |
| width | 600 |
| height | `max(70+92+input_scroll_h+10+52+result_scroll_h+16+30, 420)` |
| resizable | False |

**动态高度计算**:
- `input_scroll_h = min(220, ((n_feats+1)//2) * 52 + 6)`
- `result_scroll_h = 180`

**标题区** (`padx=24, pady=(18,10)`):

| 组件 | font | color |
|------|------|-------|
| `"▌模型推理 - {name} ({type})"` | (16,bold) | `#2D3436` |
| `"输入 N 个特征  |  输出 M 个目标"` | (11) | `#6B7280` |

**输入参数卡片** (fg=`#F3F4F6`, r=8, `fill=X, padx=24, pady=(0,10)`):

| 组件 | 规格 |
|------|------|
| 标题 "输入参数" | (14,bold), `#2D3436`, `padx=14, pady=(12,8)` |
| ScrollableFrame | h=`input_scroll_h`, fg=transparent |
| 每行 2 列 | 单列 w=230, 间距 `padx=6` |
| 特征名标签 | (11,bold), `#374151`, 截断 20 字符，截断时绑定 ToolTip |
| 输入框 | 230×32, r=6, fg=`#FFFFFF`, border=`#D1D5DB`, (12), placeholder="输入值..." |
| 默认值规则 | `.dropna()` 前置 + 空列守卫 → 整数列→众数>中位数(显示 int)，浮点列→中位数(显示 `.4f`)，其他→均值 |

**按钮行** (`fill=X, padx=14, pady=(6,12)`):

| 组件 | w | h | r | 颜色/字体 |
|------|---|---|---|------|
| 状态标签 | — | — | — | (11,bold) `#6B7280`(默认)/`#10B981`(完成)/`#EF4444`(错误) |
| 预测按钮 | 120 | 34 | 8 | (12,bold), fg=`#007AFF`, hover=`#005BB7` |

**键盘导航**: Tab 循环焦点，最后一框 Enter 触发 `on_predict()`

**预测结果卡片** (fg=`#F3F4F6`, r=8, `fill=X, padx=24, pady=(0,16)`):

| 组件 | 规格 |
|------|------|
| 标题 "预测结果" | (14,bold), `#2D3436`, `padx=14, pady=(12,8)` |
| ScrollableFrame | h=180, fg=transparent |
| 结果行 | fg=`#FFFFFF`, r=6, `fill=X, pady=2` |
| 输出名 | (12,bold), `#374151`, 截断28字符, `side=LEFT, padx=(14,0), pady=10` |
| 预测值 | (14,bold), `#6B7280`→`#007AFF`, `side=RIGHT, padx=(0,14), pady=10` |
| 置信度(分类) | (11), `#374151`, pady=8 |

### 8.4 时间序列推理弹窗（`_do_ts_inference`）

| 属性 | 值 |
|------|-----|
| title | `"时序预测 - {model_name}"` |
| win_w | `max(520, min(table_w+50, screen_w*0.85))` |
| win_h | 520 |
| resizable | **True**（支持 resize 应对超宽表格） |

**宽度计算**: `table_w = 80(label) + n_in * 130(col) + 40(padding)`

**标题区** (`padx=24, pady=(18,6)`):

| 组件 | font | color |
|------|------|-------|
| `"▌时序预测 - {name} ({自回归/外生变量})"` | (16,bold) | `#2D3436` |
| 副标题 | (11) | `#6B7280` |

**Matrix 表格区** — Canvas 双滚动架构:

```
table_outer (CTkFrame, fg=transparent)
├── Canvas (bg=#F8F9FA, h=min(260, lag_window*40+36))
│   └── table_inner (CTkFrame, fg=#F8F9FA, r=10)
│       ├── header: "时间步"(w=80) + 列名(w=130/each)
│       └── rows: t×(w=80) + inputs×(w=118)
├── h_scroll (tk.Scrollbar, side=BOTTOM)
└── v_scroll (tk.Scrollbar, side=RIGHT)
```

**Canvas 窗口宽度绑定**: `_configure_table` → `canvas.itemconfig(canvas_window, width=event.width)`

**表头行**: `fill=X, pady=(4,6), padx=8`
- "时间步" label: w=80, (12,bold), `#2D3436`, `padx=(4,0)`
- 每列 label: w=130, (12,bold), `#2D3436`, `padx=(8,0)`, 截断 14 字符

**数据行** (`fill=X, pady=1, padx=8`):
- **斑马纹交替底色**: 偶数行 `transparent`，奇数行 `#F3F4F6`，防止密集数字矩阵看串行 (`t % 2 == 1`)
- 时间步 label: w=80, (12, bold for t=0 / normal for others), `#007AFF`(t=0)/`#374151`(t-N), `padx=(4,0)`
- 输入框: w=118, h=30, r=5, fg=`#FFFFFF`, border=`#D1D5DB`, (11)
- 自动填充: 有 `_ts_last_window` 时填充 `auto_window[-(t+1), fi]`

**结果卡片区** — 水平排列微型卡片:

| 属性 | 值 |
|------|-----|
| 容器 | CTkScrollableFrame, h=240, fg=`#F8F9FA` |
| 占位卡片 | 110×68, fg=`#FFFFFF`, border=`#E5E7EB`, pack_propagate=False |
| 步标签 | (11), `#6B7280`, `pady=(6,2)` |
| 单输出值 | (18,bold), `#007AFF`, `pady=(0,8), padx=14` |
| 多输出值 | (10), `#374151`, `pady=2, padx=8` |
| 错误卡片 | 110×68, fg=`#FFFFFF`, border=`#EF4444`, (11), `#EF4444` |

### 8.5 信息/错误弹窗（`_show_info` / `_show_error`）

| 属性 | `_show_info` | `_show_error` |
|------|-------------|---------------|
| title | "提示" | "错误" |
| resizable | False | False |
| 宽度 | `min(450, max(280, max_line_len*12+40))` | 同上 |
| 高度 | `max(130, 90+line_count*30)` | 同上 |
| 消息字体 | (12), `#374151` | 同上 |
| 确定按钮 | 80×30, r=6, (12,bold), fg=`#007AFF` | 同上 |

### 8.6 ToolTip 组件

| 属性 | 值 |
|------|-----|
| 触发 | `<Enter>` 延迟 400ms |
| 隐藏 | `<Leave>` 或 `<Button-1>` |
| 生命周期 | `_destroy()` 绑定父 `Toplevel` 的 `<Destroy>` 事件，模态弹窗关闭时同步销毁，防止幽灵残留 |
| 窗口类型 | `Toplevel`, `overrideredirect=True`, `topmost=True` |
| 位置 | widget 右下方（`winfo_rootx+10`, `winfo_rooty+height+4`） |
| 样式 | `#FFFFE0` 背景, `#374151` 文字, `SOLID` 边框, (10), wraplength=400 |
| 内边距 | padx=4, pady=2 |

**防幽灵残留机制**: `__init__` 中通过 `widget.winfo_toplevel()` 查找父窗口，绑定其 `<Destroy>` 事件到 `_destroy()`。父窗口关闭时，无论鼠标是否移开，ToolTip 都会被强制清理。`_destroy()` 内含 `try/except tk.TclError` 保护，防止重复销毁。

**统管入口 `create_truncated_label()`**: 公共函数，接受 `parent, text, max_len, font, text_color, label_width, anchor` + pack kwargs。超长自动截断并绑定 ToolTip。已覆盖：FeatureRow（24chars）、推理弹窗输入标签（20chars）、TS 表头列名（14chars）。新增截断标签统一走此入口，杜绝遗漏。

---

## 9. 状态机（`_switch_task_mode`）行为规范

触发时机: 用户切换类别下拉框 → `_on_category_change` → `_switch_task_mode(category_key)`

### 9.1 变量重置表（Pitfall 7 幽灵变量防护）

| 切换场景 | 重置的变量 |
|----------|-----------|
| 切到无监督 (clustering/dim_reduction) | `ts_toggle_var→False`, `is_time_series→False`, `_has_external_vars→False`, `_ts_last_window→None`, `test_ratio→"0.2"`, `shuffle_var→True`, `output_features→[]`, 所有 `row.output_var→False` + `_update_style()` |
| 切到非回归 | `ts_toggle_var→False`, `is_time_series→False` |

### 9.2 控件显隐表

| 控件 | 分类 | 回归 | 聚类 | 降维 |
|------|------|------|------|------|
| test_ratio | show | show | **hide** | **hide** |
| shuffle_cb | show | show | **hide** | **hide** |
| ts_toggle | **hide** | show | **hide** | **hide** |
| Y 复选框（FeatureRow） | show | show | **hide** | **hide** |
| 训练按钮文字 | "开始训练" | "开始训练" | "开始聚类" | "开始降维" |
| 指标面板 | 监督行 | 监督行 | 聚类行 | 降维行 |

### 9.3 `_lock_ui` 类别感知

- 两级选择器始终锁定
- `test_ratio` / `shuffle_cb` 仅监督类别锁定
- `ts_toggle` 仅回归类别锁定
- 按钮文字按类别动态变化
- 进度文本 `_set_progress_text()` 动态刷新状态栏

---

## 10. 控件尺寸速查表

| 控件 | w | h | r | fg | 说明 |
|------|---|---|---|------|------|
| 类别下拉框 | 100 | 34 | 8 | `#007AFF` | `dropdown_fg=#FFFFFF` |
| 算法下拉框 | 200 | 34 | 8 | `#007AFF` | `dropdown_fg=#FFFFFF` |
| 测试比例下拉框 | 80 | 28 | 6 | `#E5E7EB` | `btn=#D1D5DB` |
| 参数滑块 | 100 | 20 | 5 | `#E5E7EB` | progress/btn=`#007AFF` |
| Slider+Entry(float) | — | 24 | 4 | `#FFFFFF` | w=55, border=`#D1D5DB` |
| Slider+Entry(int) | — | 24 | 4 | `#FFFFFF` | w=45, border=`#D1D5DB` |
| 参数下拉框 | 100 | 24 | 5 | `#E5E7EB` | `btn=#D1D5DB` |
| 参数输入框 | 100 | 24 | 5 | `#E5E7EB` | border=`#D1D5DB` |
| 神经元输入框 | 80 | 24 | 5 | `#E5E7EB` | border=`#D1D5DB` |
| 日期列下拉框 | 160 | 28 | 6 | `#E5E7EB` | — |
| 频率下拉框 | 130 | 28 | 6 | `#E5E7EB` | — |
| 上传数据按钮 | 100 | 36 | 8 | `#007AFF` | hover=`#005BB7` |
| navbar 功能按钮 | 90 | 36 | 8 | `#F3F4F6` | hover=`#E5E7EB` |
| 取消按钮 | 80 | 36 | 10 | `#EF4444` | hover=`#DC2626` |
| 训练按钮 | 140 | 36 | 10 | `#007AFF` | hover=`#005BB7` |
| 推理-预测按钮 | 120 | 34 | 8 | `#007AFF` | hover=`#005BB7` |
| 推理输入框 | 230 | 32 | 6 | `#FFFFFF` | border=`#D1D5DB` |
| TS 表格输入框 | 118 | 30 | 5 | `#FFFFFF` | border=`#D1D5DB` |
| 弹窗确定按钮 | 80 | 30 | 6 | `#007AFF` | — |
| 预览关闭按钮 | 80 | 30 | 8 | `#007AFF` | — |
| 进度条 | fill=X | 3 | 2 | `#E5E7EB` | progress=`#007AFF` |
| 分隔线(导航栏) | 2 | 30 | 0 | `#E5E7EB` | — |
| 指标卡片 | 120 | 80 | 8 | `#F3F4F6` | pack_propagate=False |
| TS 结果占位卡 | 110 | 68 | 8 | `#FFFFFF` | pack_propagate=False |
| Lock 横幅 | fill=X | auto | 6 | `#F59E0B` | — |

---

## 11. 数据流与线程模型

### 11.1 参数采集（`_collect_params` → 三个线程共用）

1. 读取 `_global_iter` 滑块 → 写入 `ITER_MAPPING.param` 键
2. 读取 `_neuron_entries` → 拼接 `"N,N,N"` 字符串 → `hidden_layers`
3. 遍历 `param_widgets`（跳过 `_` 前缀），按 `cfg['type']` 类型转换：
   - `int`/`slider` + int default → `int(float(val))`
   - `float`/`slider` + float default → `float(val)`
   - `boolean` → 字符串真值检测
   - `select` → `_parse_param_value`（尝试 int/float，失败保留字符串）
   - `entry` → 保持字符串

### 11.2 三线程流程

```
监督训练: _start_training → _train_thread
           → _collect_params() → create_model(algo_key, params)
           → train(X_train, y_train) → predict(X_test)
           → evaluate() → _finish()

聚类分析: _start_training → _cluster_thread
           → _collect_params() → ClusterHandler.create_model()
           → fit(X) → evaluate(X)
           → _finish_cluster(metrics)

降维分析: _start_training → _dim_reduction_thread
           → _collect_params() → DimReductionHandler.create_model()
           → fit_transform(X) → get_explained_variance()
           → _finish_dim_reduction(embedding, variance_info)
```

所有 UI 更新通过 `self.root.after(0, lambda: ...)` 回主线程。
进度反馈通过 `_set_progress_text()` 实时更新状态栏。
取消通过 `TrainingCancelled` 异常 + `_cancel_training` 标志位。

### 11.3 数据量限制（Pitfall 2）

`MEMORY_HEAVY_ALGOS = {'clustering:层次聚类', 'clustering:谱聚类', 'dimensionality_reduction:t-SNE'}`
`MAX_ROWS_HEAVY = 10000`

超限时弹窗提示并给出替代建议。
