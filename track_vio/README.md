# C 方向 · 视觉惯性里程计

正式轨迹 [est.tum](est.tum) 采用视觉 BA、100 Hz IMU 预积分、帧间惯性传播和**自主检测回环**。在全组指定的 `data/loop_seed0` 上，ATE 为 **0.1670 m**，1 s RPE 为 **0.0096 m**。相同场景换用 10 组噪声后，两项均值分别为 0.2487 m 和 0.0133 m。

[第七章](../report/ch7_c_vio.md) · [轨迹图](figures/tight_vio_trajectory.png) · [运行记录](experiments.csv) · [窗口记录](e4/tight_vio_known_bias_windows.csv)

E4、E5 均使用公共仿真数据。可选的 E7（KITTI 00）尚未运行，本文没有实车评测结果。

## 运行与验收

C 依赖 B 的视觉前端、局部 BA 和回环检测器。已有 `track_visual/` 的集成版本可直接运行。若单独克隆本分支，先在仓库根目录执行下列 PowerShell 命令，从 [B 的 PR #1](https://github.com/aaabrli/multisensors-slam-project/pull/1) 取出视觉目录供本地复现。

```powershell
if (!(Test-Path track_visual)) {
    git fetch https://github.com/aaabrli/multisensors-slam-project.git refs/pull/1/head
    if ($LASTEXITCODE -eq 0) { git restore --source=FETCH_HEAD --worktree -- track_visual }
}
```

以下命令从仓库根目录运行，使用公共平台 `platform/` 和仿真数据 `data/loop_seed0`、`data/loop_seed0_ideal`。本次使用 Python 3.11.18、NumPy 2.4.6。

```powershell
conda activate sensor
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -B -m unittest discover -s track_vio/tests -v
python -B -m track_vio.tight_coupled
python -B -m track_vio.e4_compare
python -B -m track_vio.e5_sensitivity
```

主程序默认更新 `est.tum` 和轨迹图。E4、E5 分别更新自己的轨迹、逐窗记录、指标表与报告配图。三条命令都会向 `experiments.csv` 追加记录。检查主程序输出应有 1,857 帧、373 个关键帧、61 个融合窗口，全部达到停止条件。`est.tum`、`e4/tight_vio_known_bias.tum` 和 `e5/frequency_100hz.tum` 应逐帧一致。

默认在局部 VIO 轨迹上调用 B 的回环检测器。`--fixed-loop` 复用纯视觉回环边，`--no-loop` 直接输出局部解，`--no-imu` 复现 B 的纯视觉系统。单独运行对照时指定输出路径，保留正式结果。

```powershell
python -B -m track_vio.tight_coupled --no-imu --no-log --out "$env:TEMP/c_visual.tum" --plot "$env:TEMP/c_visual.png"
python -B -m track_vio.tight_coupled --fixed-loop --no-log --out "$env:TEMP/c_fixed.tum" --plot "$env:TEMP/c_fixed.png"
python -B -m track_vio.tight_coupled --no-loop --no-log --out "$env:TEMP/c_local.tum" --plot "$env:TEMP/c_local.png"
python -B -m track_vio.tight_coupled --data data/loop_seed0_ideal --out track_vio/est_vio_ideal.tum --plot track_vio/figures/tight_vio_ideal.png
```

### 多种子验证与绘图

```powershell
python -B -m track_vio.validate_dense --jobs 4
python -B -m track_vio.validate_dense --extra-loops --jobs 4
python -B -m track_vio.repeat_seeds --jobs 4
python -B -m track_vio.plot_repeats
```

- `validate_dense` 对种子 0 至 9 分别检查两条纯视觉基线，比较旧版、视觉插值、最终主线及两档求解预算。每个种子的视觉基线通过逐帧核对后才进入融合验证。
- `validate_dense --extra-loops` 单独复核种子 10 至 19 的三种回环策略，仅用于扩展对照。
- `repeat_seeds` 在同一批种子上复跑视觉 BA 加回环以及 E5 六种条件。每个种子只计算一次视觉输入，复用于六种条件。
- `plot_repeats` 从 `validation/` 和 `repeat/` 重绘多种子图和帧间对照图，同步输出到 `report/figures/`。已有实验数据时只需运行这一条。

`--jobs` 表示并行进程数。种子 0 直接读取公共数据，种子 1 至 19 在 C 线临时目录生成，只有传感器噪声发生变化。每组先写 TUM 再调用平台 `evaluate`，不做后验对齐。复跑时，两个结果目录会生成 `seed0.npz` 至 `seed9.npz`，保存时间戳和各组位姿。仓库保留逐次指标、汇总表及绘图需要的 `validation/seed0.npz`，其余中间数组在本地生成。表中跨种子结果为均值 ± 样本标准差。

## 关键帧间的运动估计

每 0.5 s 取一个关键帧，末帧始终保留。每窗最多 15 个关键帧，前移 6 个。保留 B 的视觉相对位姿、像素观测和权重。加入 IMU 后联合优化位姿、速度和路标。初速度沿初始航向给定为 1 m/s。正式配置使用仿真已知零偏，在局部融合轨迹上重新检测回环。

从左端优化状态逐个 IMU 样本积分，在每个相机时刻输出预测位姿。三次函数修正右端位置和速度差，航向沿最短弧修正。该步骤需要右端优化状态，属于离线平滑。以下帧间对照固定纯视觉回环边，以便只改变中间帧的恢复方式。

| 10 组均值 | ATE (m) | 全帧 RPE (m) | 关键帧对 RPE (m) | 中间帧对 RPE (m) |
| --- | ---: | ---: | ---: | ---: |
| 旧版逐帧 VIO | 0.8311 | 0.0195 | 0.0194 | 0.0195 |
| 新版沿用视觉轨迹修正 | 0.3224 | 0.1010 | 0.0149 | 0.1127 |
| **新版 IMU 传播和端点修正** | **0.3131** | **0.0148** | **0.0149** | **0.0148** |

后两组在每个种子上的 373 个关键帧位姿完全一致。使用 IMU 传播后，中间帧对的 RPE 从 0.1127 m 降至 0.0148 m。正式主线沿用这一传播方法，随后自主检测回环。

[帧间对照图](validation/frames.png) · [关键帧核对](validation/endpoints.csv) · [逐次结果](validation/runs.csv) · [汇总](validation/summary.csv)

## E4 · 视觉与视觉惯性对照

| 组别 | 种子 0 ATE (m) | 种子 0 RPE (m) | 10 组 ATE (m) | 10 组 RPE (m) |
| --- | ---: | ---: | ---: | ---: |
| 视觉里程计 | 5.0681 | 0.2276 | — | — |
| 纯 IMU | 2.9153 | 0.0620 | — | — |
| 视觉局部 BA | 2.2801 | 0.1745 | 3.0774 ± 0.7603 | 0.1763 ± 0.0086 |
| 局部 BA + IMU | 0.2575 | 0.0115 | 0.4862 ± 0.2126 | 0.0141 ± 0.0025 |
| 视觉 BA + 回环 | 1.7312 | 0.1732 | 1.1662 ± 0.4044 | 0.1753 ± 0.0089 |
| VIO + 固定回环 | 0.5746 | 0.0140 | 0.3131 ± 0.1296 | 0.0148 ± 0.0024 |
| **VIO + 自主检测回环** | **0.1670** | **0.0096** | **0.2487 ± 0.0895** | **0.0133 ± 0.0022** |

关闭 IMU 后，B 的局部和带回环两条基线在 10 个种子上均逐帧复现。端到端比较中，两组用同一检测器，各自生成回环边。相比 B，正式主线的平均 ATE 和 RPE 分别降低 **78.7% 和 92.4%**。另将两组迭代上限都设为 50 次并固定视觉回环边，两项降幅为 73.1% 和 91.5%。

[视觉基线核对](validation/verification.csv) · [种子 0 表](e4/summary.csv) · [配对图](validation/paired.png) · [局部和回环误差](validation/errors.png) · [轨迹](e4/trajectories.png) · [位置误差](e4/position_errors.png)

### 回环策略对照

| VIO 回环策略 | 种子 0–9 ATE / RPE (m) | 种子 10–19 ATE / RPE (m) | 全部 20 组 ATE / RPE (m) |
| --- | ---: | ---: | ---: |
| 无回环 | 0.4862 / 0.0141 | 0.4361 / 0.0146 | 0.4611 / 0.0144 |
| 固定视觉回环 | 0.3131 / 0.0148 | 0.3551 / 0.0164 | 0.3341 / 0.0156 |
| **自主检测回环** | **0.2487 / 0.0133** | **0.2598 / 0.0139** | **0.2543 / 0.0136** |

三种策略共享每个种子的同一条局部融合轨迹。种子 0 上，固定的 6 条视觉回环让 ATE 上升，自主检测得到的 5 条边让 ATE 下降。20 组中，自主检测在 18 组上优于无回环，在 13 组上优于固定回环，均按 ATE 比较。

[三组对照图](validation/loops.png) · [无回环](e4/vio_local.tum) · [固定回环](e4/vio_fixed.tum) · [自主检测](e4/tight_vio_known_bias.tum) · [额外 10 组](validation/extra_loops.csv)

## E5 · 频率与零偏敏感性

相机保持 10 Hz，预积分和中间帧传播均使用对应频率的样本。后 3 组在 100 Hz IMU 上注入陀螺仪零偏 0.01 rad/s 和加速度计零偏 (0.05, −0.03) m/s²。估计组用整段视觉 BA 与回环轨迹离线标定常值零偏。

| IMU 条件 | 种子 0 ATE (m) | 种子 0 RPE (m) | 10 组 ATE (m) | 10 组 RPE (m) |
| --- | ---: | ---: | ---: | ---: |
| 100 Hz | 0.1670 | 0.0096 | 0.2487 ± 0.0895 | 0.0133 ± 0.0022 |
| 50 Hz | 0.2093 | 0.0122 | 0.2772 ± 0.0841 | 0.0147 ± 0.0030 |
| 20 Hz | 0.2927 | 0.0203 | 0.2931 ± 0.0954 | 0.0206 ± 0.0022 |
| 注入后不补偿 | 18.6524 | 0.4713 | 18.9129 ± 0.9092 | 0.4787 ± 0.0066 |
| 已知零偏 | 0.1763 | 0.0096 | 0.2558 ± 0.0950 | 0.0133 ± 0.0022 |
| 离线估计零偏 | 0.2444 | 0.0175 | 0.9018 ± 0.7842 | 0.0572 ± 0.0485 |

每种条件都从自己的局部解重新检测回环。100 Hz 的两项平均误差最低。未补偿组全部 10 次都未检出回环，保留漂移轨迹。已知零偏补偿后，回环前的最大位置差小于 $10^{-12}$ m。回环候选的排序对浮点误差敏感，种子 0 上补偿组与原始组分别选出 6 条和 5 条边，最终 ATE 相差 9.3 mm。

[零偏补偿逐帧核对](repeat/bias_check.csv) · [种子 0 表](e5/summary.csv) · [频率与零偏](e5/sensitivity.png) · [位置误差](e5/position_errors.png) · [逐次结果](repeat/runs.csv) · [汇总](repeat/summary.csv) · [多种子图](repeat/sensitivity.png)

## 文件与历史对照

- `tight_coupled.py` 提供统一命令行与 `run_tight_vio`。旧版函数改名为 `run_legacy_vio`，供复核使用。
- `visual_imu_ba.py` 组装视觉和 IMU 因子，`dense_vio.py` 完成帧间恢复与回环策略切换。多频事件、预积分、因子分别见 `event_buffer.py`、`preintegration.py`、`vio_factors.py`。
- `validation/` 的 `loop_redetect` 是正式主线，`ba_on` 是无回环 VIO，`loop_on` 是固定回环 VIO。`off` 与 `on` 表示关闭和开启 IMU。`off50`、`on7` 用于同等迭代预算复核。`legacy` 是旧版逐帧 VIO，`interpolated` 是保留视觉轨迹修正的版本。
- [旧版路标与 Huber 对照](comparison/summary.csv)（[配图](../report/figures/c_window_comparison.png)）、[仅重投影的退化案例](ablation/summary.csv)、[未优化中间帧的 BA 对照](baseline_ablation/summary.csv)均留作历史记录。正式 E4、E5 使用本页上方的结果。
- [B 的局部 BA 交叉复核](ba_check.csv)需要 SciPy。在包含 SciPy 和项目依赖的环境中运行下列命令。若单独使用 SciPy 环境，可用 `--sensor-python` 指定运行视觉前端的 Python 路径。

```powershell
python -B track_vio/check_ba_scipy.py
```
