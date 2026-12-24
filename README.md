# Calibrate Probe

**简体中文** · [English guide](README.en.md) · [下载源码 ZIP](https://github.com/PhysXu/calibrate_probe/archive/refs/heads/main.zip)

**Calibrate Probe 从 4D-STEM 衍射数据标定电子探针，并导出 PtyRAD 初始参数。** 拖入 NPY 或 HDF5 文件，核对真空区与样品区，即可拟合扫描几何、光阑、像差和部分相干性。导出的 HDF5 文件包含多模式复探针、全部扫描中心和单位复振幅物体。

界面为中文，标定和导出均在本机完成。适合有深真空区且片内晶格清晰的薄样品。第一次使用可直接运行内置示例，无需准备实验数据。

![合成边缘的虚拟 ADF 分区、真空衍射与三个探针模式](docs/overview.png)

由 `calibrate_probe.ipynb` 的算法独立整理。桌面交互参考 [iCOM Crop](https://github.com/PhysXu/iCOM_crop)。运行软件无需安装 Jupyter、PyTorch、PtyRAD 或 py4DSTEM。本文中的界面图只使用程序自带的合成数据。

| [光阑与像差](docs/optics.png) | [全部模式](docs/modes.png) | [参数与导出](docs/report.png) |
| --- | --- | --- |
| [![iCOM、真空光阑、瞳面相位与频谱](docs/optics.png)](docs/optics.png) | [![探针强度和相位](docs/modes.png)](docs/modes.png) | [![旋度、仿射矩阵和拟合读数](docs/report.png)](docs/report.png) |

## 启动

使用 Python 3.10 或以上版本，推荐 Python 3.12。解压源码 ZIP 并进入包含 `requirements.txt` 的目录，在虚拟环境里安装依赖。

**macOS / Linux**

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python calibrate_probe.py
```

macOS 也可双击 `启动 Calibrate Probe.command`。脚本优先使用本目录的 `.venv`，也会查找已激活的 Conda 环境、用户目录中的 HyperSpy Bundle 和系统路径中的 Python。若下载后没有执行权限，可在仓库目录运行 `bash "启动 Calibrate Probe.command"`。

**Windows**

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe calibrate_probe.py
```

安装完成后可使用 `start.bat`。已有依赖的环境可直接运行 `python calibrate_probe.py "path/to/data.npy"`。这里提供源码和启动脚本，运行环境由用户本机提供。

## 从 4D 数据到探针

1. **熟悉示例。** 启动时自动生成旋转角为 +18° 的合成晶格边缘。默认拟合约为 +17.96°，光阑半径约为 8.20 px。示例按弱相位近似计算移位光阑的干涉，并用不同离焦的加权强度模拟部分相干性。示例与实验数据走同一拟合过程。点击“合成示例”会恢复示例参数。
2. **打开数据。** 点击“打开数据”或拖入 NPY、H5、HDF5。四维实数数组的固定顺序为 `[Y, X, qy, qx]`，两个扫描方向等步长、探测器为正方形。若 NPY 已展平为 `[帧数, qy, qx]`，请填写慢扫描方向 Y 点数。HDF5 若有多个四维数据集会提示选择。二维 HAADF 图不能单独用于标定。NPY 以只读内存映射打开，矩计算分块读取。
3. **核对实验参数。** 切换文件会沿用当前数值。请手动确认加速电压 kV、会聚半角 mrad、扫描步长 nm。默认 60、32、0.03125 来自示例，不能替代仪器记录。探针边长填 0 使用全帧，或输入不超过探测器尺寸的正偶数，按光阑中心取窗。所有扫描点始终保留。
4. **开始标定。** 青色为深真空，橙色为片内。估计的真空区应没有样品，片内区应避开边缘。可以在“分区与拟合设置”手动指定虚拟 ADF 内半径、暗场阈值、两侧取样距离、质心平滑、轴序、180° 分支、最高阶和扫描频率。修改后需要重新标定。鼠标滚轮缩放，拖动平移，双击复位。
5. **复核结果。** “光阑与像差”显示 iCOM、光阑振幅、瞳面相位和片内频谱。检查青圈是否覆盖清晰晶格峰。“全部模式”显示各模式的实空间强度和相位。强度开平方显示，独立归一。相位隐藏强度低于峰值 0.1% 的区域。模式数可在拟合后直接改变，例如从 3 改到 6，无需重读原始 4D 数据。超过互强度数值秩时会提示。
6. **导出探针。** 选择父目录。程序在临时目录写入并回读校验，然后创建独立的时间戳目录。点击“复制 init_params”复制配置片段。程序不修改原数据或已有的 YAML，也不启动重构。

## 如何接入 PtyRAD

将导出的 `init_params.yaml` 中的**同名设置合并**到一份完整的 PtyRAD 配置，保留求解器、损失和重构等其他章节。请勿重复写入顶层 `init_params`。以下以三模式为例，生成的片段会自动填入本机真实路径、采样标尺、尺寸和窗口。

```yaml
init_params:
    probe_source: py4DSTEM
    probe_params: '/path/to/probe_3m.h5'
    probe_pmode_max: 3
    pos_source: py4DSTEM
    pos_params: '/path/to/probe_3m.h5'
    obj_source: py4DSTEM
    obj_params: '/path/to/probe_3m.h5'
    probe_aberrations: {}
    probe_z_shift: null
    pos_scan_affine: null
    pos_scan_rand_std: null
```

输出面向 PtyRAD 1.0.0。若要用全部扫描点，确认 `recon_params.INDICES_MODE.mode` 为 `full`。三个路径指向**同一文件**。模式数应一致，避免截断或额外补模。角度和仿射已体现在位置中，像差已包含在复探针中。移动文件后需同步更新路径。标定得到的是初始值，后续是否更新探针与位置由重构配置控制。

导出的 `probe_pmode_init_pows: [0.02]` 供 PtyRAD 在模式不足时补模。按这里生成的配置运行时，文件中的模式数与 `probe_pmode_max` 相同，功率已包含在各个复探针中。要改用六个标定模式，请在界面改成 6，重新导出并同步更新三个路径和模式数。

| 文件 | 内容 |
|---|---|
| `probe_3m.h5` 等 | `probe` 为 (模式, y, x) complex64，`positions_px` 为 (扫描点, 2) 的 (y,x) 中心，`object` 为二维单位复振幅。另含 `mode_fraction`、`affine_yx`、`scan_yx` |
| `calibration.npz` | 分区、质心、iCOM、旋度、光阑、相位、所选频率、拟合参数和完整几何 |
| `aberrations.csv` | 多项式的径向阶数、角向阶数、正余弦分量及弧度系数 |
| `checks.json` | 读取参数、取窗、两种轴序的最小旋度、判向相关系数、分支、拟合相关性、模式占比、正交与回代误差 |
| `init_params.yaml` | 专用于当前数据和标定的配置片段，引用原始测量文件 |
| `example.npy` | 仅导出合成示例时提供，使示例配置也有对应的测量文件 |

输出文件中会记录本机路径。共享前请检查数据与路径隐私。原始数据按 x 先变化的 C 顺序对应扫描坐标。若有探测器转置或取窗，生成的配置保留原始 `meas_Npix`，在 `meas_reshape` 后依次执行 `meas_flipT` 和 `meas_crop`。标定时的逐帧剂量校正只用于估计光阑和拟合响应，重构时对原始测量使用全局归一化。

## 计算约定与限制

- 先拟合明场盘。通过虚拟 ADF 与距离变换选择真空区和片内区。标定阶段排除低剂量或质心偏离过大的候选帧，但保留原始扫描次序和所有位置。遇到非有限值或零剂量无法导出时应检查数据源。
- 对平滑的质心场计算最小绝对旋度，比较原轴序与交换轴序。角度表示扫描坐标到所选衍射坐标的映射，矩阵作用于 (y, x) 列向量。用片内高通 iCOM 和虚拟 ADF 的相关性区分 180° 分支，假定薄样品投影势与暗场正相关。厚样、多重散射、对比反转或镜像可能破坏这一假设。
- 用深真空平均强度的平方根标定光阑振幅，保留分数像素中心。角采样为半角除以光阑半径。按相对论波长计算实空间像素大小。单张真空强度图不能独立确定像差。
- 从片内频谱提取衍射响应，在弱相位近似下联合拟合扫描形变、归一化瞳面相位和离焦展宽引起的部分相干性。自动频带适合示例的晶格尺度。也可手填至少四个不共线的 (qy, qx) 频率，单位为 1/Å。相位多项式系数以 rad 表示，不能直接填入显微镜 C10、C12 或 Cs。高阶拟合可能不唯一。
- 以归一化半径平方 z 建模，互强度为 `a_i a_j exp(-σ²(z_i-z_j)²/2)`，σ 为无量纲量。低秩分解后保留前 k 个模式，逐像素恢复总光阑强度并正交化，乘以像差相位后做中心化逆 FFT。强度和正交误差用于数值自检，不能证明物理解唯一或高阶模式全部可辨。
- 适用于具备足够深真空、可辨片内晶格及足够扫描点的薄样品。无真空区、片内区域过小或分支判定不清时会给出提示。请先检查分区和实验参数，避免为通过判据而任意指定分支。

## 开发与测试

```sh
python -B -m unittest discover -s tests -v
python calibrate_probe.py --self-test
```

测试使用合成数组和临时目录，覆盖已知角度、180° 反向、模式功率与光阑回代、HDF5 转置与取窗、无效输入、后台取消、模式切换和导出。第二条命令会用合成数据离屏启动界面、完成标定与导出，并在退出时清理临时数据。Linux 桌面若缺少 Qt 的系统图形库，需按发行版安装相应依赖。

- `calibrate_probe.py` 和 `probe_view.py` 提供界面与后台任务。
- `probe_core.py` 提供 `Settings`、`calibrate` 和 `make_probe`。
- `probe_io.py` 管理数据源、输出文件和回读校验。
- `probe_demo.py` 提供可重复的合成示例。

### 在 macOS 上构建应用

建议使用仅装有上述依赖的本机 Python 虚拟环境，在仓库目录运行以下命令。构建脚本会生成应用图标，检查本机临时签名并执行离屏自检。可将第二条命令的输出目录改成新的空目录。

```sh
.venv/bin/python -m pip install 'pyinstaller>=6.11,<7'
.venv/bin/python build_macos.py dist
```

完成后可在 Finder 双击 `dist/Calibrate Probe.app`。应用面向构建机的处理器架构，没有 Apple 开发者签名或公证。
