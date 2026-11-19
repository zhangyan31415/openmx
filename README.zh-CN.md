# OpenMX CPU：对称性优化

简体中文 · [English](README.md)

这是基于 [OpenMX](https://www.openmx-square.org/) 的 CPU 优化版本，主要改进对称性分块求解、密度矩阵计算及内存使用。同一个可执行文件包含 NSOC 和 SOC 路径，使用普通 OpenMX 输入文件和 MPI 启动方式。

CPU 实现在 `develop` 分支。

[安装](#1-获取与安装) · [NSOC → SOC](#3-nsoc一步-soc-与-hs-输出) · [容差与错误处理](cpu/docs/SYMMETRY_TOLERANCE.md)

## 实测加速与内存

在 **3,786 原子**的扭转双层 MoTe₂ 超胞上，D₃ 优化版将总耗时从
**17.81 小时降到 1.24 小时**（加速 **14.32 倍**），峰值内存从
**2,206 GiB 降到 218 GiB**（减少 **90.1%**）。

![OpenMX 性能对照：七个材料和对称性系列的总耗时（h）与峰值内存（GiB）随原子数变化](cpu/docs/benchmarks/bigmem_20261119/scaling.svg)

图中包含 **50 组配对实测**，覆盖五种材料、七个材料／堆垛／对称性组合。
每对使用相同结构、基组和节点，统一采用 **128 MPI × 1 线程、150 Ry、
SCF 阈值 10⁻⁶ Ha**。总耗时包括 Γ 点非磁 NSOC 收敛和从各自
NSOC 检查点启动的一步 SOC，峰值内存取两个阶段的较大值。50 组结果与原版
OpenMX 的总能偏差均在 **0.068 meV/原子**以内（中位数 **0.8 µeV/原子**）。

[逐尺寸及分阶段数据（CSV）](cpu/docs/benchmarks/bigmem_20261119/paired.csv) ·
[计算配置和测量口径](cpu/docs/benchmarks/bigmem_20261119/README.md) ·
[此前的 64 进程测试](cpu/docs/benchmarks/regular256_20261110/README.md)

## 25 种材料的历史规模测试

此前 bigmem 批次覆盖 **25 种材料、127 组结构，最小到 3.89°**。图中展示通过当时能量门限的 122 组结构（24 种材料）；WTe₂ 的 5 组未通过，原数据保留。这批使用**早期专用优化版**，统一 128 MPI × 1，每对原版／优化版在同一节点完成，与上面的 50 组测试分开呈现。

![历史测试：原子数与加速比](cpu/docs/benchmarks/bigmem_historical_20261022/historical_speedup_scaling.svg)

较大体系总体获得更大的收益：MoTe₂ 从 **222 原子的 1.45 倍增至 1,302 原子的 3.97 倍**；GaTe 在 **1,736 原子达到 4.56 倍**。历史批次的内存记录口径不同，此处不混绘。[数据与绘图复现](cpu/docs/benchmarks/bigmem_historical_20261022/README.md)。

## 当前 CPU 基线

当前分支基于已验证的 **v6-clean** 原生 SCF 与内存基线，保持标准 OpenMX 的积分网格截断、SCF 阈值和初始密度默认行为。详见 [v6 基线说明](cpu/docs/V6_BASELINE.md) · [相对上一版 CPU 分支的改动](cpu/docs/CHANGES_V6.md)。

## 1. 获取与安装

已验证的构建环境：Linux、Intel oneAPI 2022.3 classic 编译器、Intel MPI 2021.7.1、MKL 2022.2.1。随包的 Python 依赖环境包含 NumPy、SciPy、spglib，以及用于目标能带的复数 PETSc/SLEPc。构建器要求对应的 oneAPI 目录布局，详见[构建说明](cpu/docs/BUILD.zh-CN.md)。

开启 `scf.Symmetry on` 需要 Python 环境中的 NumPy、SciPy 和 spglib。spglib 由 MPI 主进程在启动阶段调用，用于识别几何对称性，不参与逐步 SCF，也无需链接进 OpenMX 二进制。显式设置 `scf.Symmetry off` 时不调用这套 Python 工具；源码构建本身仍需要 Python。

```bash
git clone --branch develop --single-branch \
  https://github.com/zhangyan31415/openmx.git openmx-cpu
cd openmx-cpu

conda env create -f cpu/environment.yml
conda activate openmx-cpu

# 改为实际的 oneAPI 安装路径；在计算节点上编译。
OPENMX_ONEAPI=/path/to/oneapi
source "$OPENMX_ONEAPI/setvars.sh"
python cpu/build.py --profile unified \
  --oneapi-prefix "$OPENMX_ONEAPI" \
  --output "$(pwd)/build/cpu" --jobs 8 --execute
```

`build/cpu` 必须是尚不存在的目录。构建会生成 `openmx-cpu`、配套的 `resources/`、日志和来源清单，OpenMX 与 ELPA 均从仓库源码编译。原子基组和赝势另行提供，在输入中通过 `DATA.PATH` 指定。

## 2. 开启对称性并运行

将对称性开关放在输入前部，与其他 SCF 设置放在一起，位于长坐标块之前。先复制本材料已有的可运行输入，再替换下面的控制区；物种、基组、晶胞和坐标块仍完整保留。新的 NSOC 计算例如：

```text
System.Name                    openmx
System.CurrrentDirectory        ./
DATA.PATH                      /path/to/DFT_DATA19
MD.Type                        Nomd
HS.fileout                     on
level.of.fileout                0
scf.SpinPolarization           off
scf.SpinOrbit.Coupling         off
scf.Symmetry                   on
scf.restart                    off
scf.EigenvalueSolver           Cluster
scf.eigen.lib                  elpa2
scf.Kgrid                      1 1 1
scf.Mixing.Type                rmm-diis
scf.Mixing.History             30
scf.Mixing.StartPulay           15
scf.energycutoff               150
scf.criterion                  1.0e-7
```

可选设置 `scf.Symmetry.Tolerance 1.0e-3`，表示几何匹配容差上限，单位 **Å**；只写 `on` 时默认 `5.0e-5`。自动扫描会实际覆盖用户指定的上限。若未找到可用群，程序在 SCF 开始前停止，并区分“较宽容差下找到候选”“范围内仅有恒等操作”“映射／群验证失败”等原因；额外探测只作诊断，不放宽求解容差或修改结构。[容差设置与失败处理](cpu/docs/SYMMETRY_TOLERANCE.md)。

默认关闭，也可显式写 `scf.Symmetry off`。开启后，程序自动识别并验证可用子群、准备对称基，并按输入、线程数和绑核情况启用已验证且兼容的求解与内存优化，无需用户生成 JSON 或单独运行准备工具。初始化时由 rank 0 在普通 `System.Name.out` 前部和标准输出写入对称性表：采用的群、操作数量、几何残差及各操作的旋转和平移。残差使用科学计数法，矩阵数值噪声仅在显示时归整。映射错误或求解检查失败时明确停止；通用 SOC 显式投影 H/S 时，原始空间协变残差仅作诊断。

在已加载上述 oneAPI 运行库和 Python 环境的计算节点上，照常运行，例如 **64 MPI × 1 线程**：

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mpirun -np 64 ./build/cpu/openmx-cpu input.dat -nt 1
```

多节点仍使用同一个程序，通过站点的 MPI／调度器设置节点、进程数和绑定。移动安装时，须将二进制和旁边的 `resources/` 一起移动，并保留构建时的 Python 环境。

## 3. NSOC、一步 SOC 与 H/S 输出

目前验证的工作流是**固定结构、非磁性、Gamma 点：NSOC 收敛后，从其自身检查点接一步 SOC**。输入使用 `Cluster` 或 Gamma `Band`，以及 `scf.eigen.lib elpa1` 或 `elpa2`。NSOC 和 SOC 输入均加入 `scf.Symmetry on`，保持结构、基组、物理参数及 MPI 布局一致；SOC 使用原生 C2N 重启。具体输入及重启要求见[运行说明](cpu/docs/WORKFLOW.zh-CN.md)。一步 SOC 不等于 SOC 自洽收敛。

需要 H/S 时另设普通参数 `HS.fileout on`。开启对称性后，受支持路径导出与所选群投影一致的 H/S。OpenMX 基组非正交，后处理必须使用匹配的 S。

NSOC 和 SOC 使用独立目录，避免后一步覆盖前一步的输出：

```text
case/
  nsoc/input.dat    # 从头 NSOC；System.Name openmx
  soc/input.dat     # 同一材料输入，替换为下列 SOC 控制区
```

SOC 输入保留相同结构、基组、物理设置及 MPI／线程布局，替换对应控制项：

```text
System.Name                    openmx
System.CurrrentDirectory        ./
scf.SpinPolarization           NC
scf.SpinOrbit.Coupling         on
scf.Symmetry                   on
scf.restart                    c2n
scf.restart.filename           openmx
scf.maxIter                    1
```

先准备好两个输入，SOC 目录使用**未运行过的新目录**。两份输入均设 `System.CurrrentDirectory ./`，确保输出写入各自目录（这是 OpenMX 原有关键字拼写）。若构建位置不同，将 `OPENMX_BIN` 改为实际绝对路径。下面在已分配的计算资源上执行：

```bash
OPENMX_BIN="$(pwd)/build/cpu/openmx-cpu"  # 在切换目录之前解析绝对路径
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

(cd case/nsoc && mpirun -np 64 "$OPENMX_BIN" input.dat -nt 1 > stdout.log 2>&1)
```

确认 NSOC 实际收敛且正常结束后，在同一个 shell 中继续：

```bash
cp -a case/nsoc/openmx_rst case/soc/
(cd case/soc && mpirun -np 64 "$OPENMX_BIN" input.dat -nt 1 > stdout.log 2>&1)
```

NSOC 日志须确认正常结束与实际收敛（`CPU_NSOC_SYM_FINAL ... converged=1`），达到步数上限不算收敛；SOC 日志须确认 `<Restart> Found restart files`、恰好一步 SCF 及正常结束。两个目录分别保留自己的 `openmx.out`、`openmx.scfout` 和 `openmx_rst/`。

固定结构的一步 SOC 使用 `Cluster`、RMM-DIIS、每个 MPI 进程 1 线程时，`scf.Symmetry on` 会为专用和通用自旋求解器自动选择兼容的低内存与流式 VNA 路径，也包括 `C3h`、`D3h`、`D2h`、`C2h` 等水平镜面群，无需额外优化开关。`.out` 开头会显示 **SOC memory policy**、**VNA streaming mode** 及选择原因。

同一份摘要还会显示 **Solver path（实际求解路径）**、**Geometry tolerance（几何容差上限）** 和 **Detected at（实际检测容差）**。点群选择、对称分块和内存策略均自动完成；支持的输出配置与诊断开关见[运行说明](cpu/docs/WORKFLOW.zh-CN.md)。

<details>
<summary>常见安装与重启问题</summary>

| 现象 | 处理方式 |
|---|---|
| 开启对称性时报错缺少 Python 包 | 确保计算节点可访问包含 NumPy/SciPy/spglib 的构建期 Python 环境，无需安装 moirekp。 |
| 移动安装目录后找不到准备脚本 | 将可执行文件与同级 `resources/` 目录一并移动，并保持记录的 Python 环境可用。 |
| SOC 阶段找不到重启文件 | 确保 `scf.restart.filename` 与 NSOC 的 `System.Name` 一致，将 `*_rst/` 复制进 SOC 目录，并保持相同 MPI／线程布局。 |
| 程序正常退出但 NSOC 未收敛 | 检查收敛标记与残差，不要从达到步数上限但未收敛的检查点继续运行 SOC。 |
| 实际选用了不同的求解路径 | 查看 `.out` 开头的 `Solver path` 与 `Path reason`；点群／取向、观测量及高级协变参数均会影响路径选择。 |
| 拉取新源码后已安装程序行为未变 | 重新编译到新的输出目录（准备脚本与资源随可执行文件一起安装）；正在运行的目录保持不动。 |

</details>

计算能带时，保留普通的 `Band.Nkpath` 和 `<Band.kpath` 路径设置，再写：

```text
Band.dispersion       on
Band.Solver           Auto
Band.NumBands         20
Band.ReferenceEnergy  Fermi
```

程序通过 SLEPc 直接求原生稀疏 H/S 在参考能量附近的 20 条带。默认参考为本次费米能；也可填数值，表示 **eV 单位的绝对能量**。仍输出普通 `.Band` 文件，其中能量单位保持 **Hartree**。不写 `Band.NumBands` 或设为 0，沿用原来的完整谱路径。启动命令不变，不需要单独导出、转换或安装 moirekp，详见[目标能带说明](cpu/docs/TARGETED_BANDS.md)。

求**全带**时，写 `Band.NumBands 0`，方法可选 `Band.Solver EVR` 或 `Auto`。
也可手动指定 `LAPACK`／`GVD`、`SLEPc`、`Legacy`。GVD/EVR 只求能量，省去整套波函数。
不写方法时保留之前按条数选择的兼容行为；方法设置只控制能带后处理。

## 4. 实现与验证范围

- 支持 `C2/C3/C4/C6`、`D2/D3/D4/D6`、反演 `Ci`、镜面 `Cs`，以及旋转与镜面联合群 `C2h/C3h/D2h/D3h`。水平镜面实际参与对称基构造和 H/S 投影；输入设置见[对称性说明](cpu/docs/INPUT_SYMMETRY.zh-CN.md)。
- 对称投影会使离散算子对称化并改变 SCF 轨迹；用于新材料体系或力敏感任务时，建议核对能量与受力精度。
- 上文 50 组性能数据覆盖 5 种材料、150–3,786 原子，对应数据页记录的源码快照。原生正确性回归另行比较匹配的 H/S、密度与受力，不与计时测量混在一起。
- 本次统一内存／镜面群更新通过 308 项单元测试（1 项外部 H/S 样本测试跳过），以及 11 组 SOC、2 组从头 NSOC 配对回归。原生算例覆盖 HgI₂ D2/C2、九原子 MoTe₂ C3h 测试结构及旧 C3 路径；见[验收结果与实测内存](cpu/docs/benchmarks/gsoc_mirror_20261120/README.md)。

[统一 SOC 内存与镜面群](cpu/docs/GSOC_MIRROR_MEMORY.md) · [128 进程加速与内存基准](cpu/docs/benchmarks/bigmem_20261119/README.md) · [原生开关验收](cpu/docs/NATIVE_SYMMETRY_VALIDATION_20261106.md) · [数值验收标准](cpu/docs/ACCEPTANCE.zh-CN.md)

## 代码目录与来源

| 目录 | 内容 |
|---|---|
| `cpu/vendor/` | OpenMX、ELPA 源码及许可 |
| `cpu/overrides/` | 优化求解器与内存内核 |
| `cpu/geometry/` | 对称性识别与表示构造 |
| `cpu/tools/` | 运行、对照与基准工具 |
| `cpu/tests/`, `cpu/docs/` | 测试与详细文档 |

[CPU 文档入口](cpu/README.md)。OpenMX 和 ELPA 的原作者版权与许可保留在源码及 `cpu/vendor/` 中；来源记录见 `cpu/vendor/ORIGINS.json`。

GPU 部分源自他人的 [dc1394/openmx4.0_gpu](https://github.com/dc1394/openmx4.0_gpu)，相关说明请参阅原项目。
