# Stereo-NEC 轻量初始化接入计划

## 目标与范围

在现有双目度量初始化中加入可选的 Normal Epipolar Constraint（NEC）陀螺仪
bias 估计，以更可靠的 `bg` 重积分 IMU，再沿用现有固定尺度速度/重力对齐。
第一阶段不移植 Stereo-NEC 的 IMU-only MAP、Joint Visual-Inertial BA、ORB 特征提取、
额外 LK 跟踪或 ORB-SLAM3/g2o 基础设施。

目标流程：

```text
双目米制深度 -> PnP 位姿/路标
                    |
跨帧已有特征 ID -> NEC(bg，约 5 帧) -> 质量门控/回退
                    |
                 IMU 重积分
                    |
             固定尺度 v、g 对齐
                    |
            现有非线性 VIO 优化
```

## 当前代码中的接入点

- `Estimator::processImage()` 在窗口满时调用
  `Estimator::stereoMetricInitialStructure()`。
- `stereoMetricInitialStructure()` 先通过双目深度建立米制路标，再逐帧调用
  `solveStereoMetricPnP()`，之后调用 `MetricVisualIMUAlignment()`。
- `MetricVisualIMUAlignment()` 当前先调用 `solveMetricGyroscopeBias()`，该函数使用
  PnP 视觉相对旋转和预积分旋转 Jacobian 解一个 3x3 线性系统，然后重积分；随后
  `solveMetricLinearSystem()` 求各帧速度和重力。
- 因此 NEC 应插在 PnP 已完成、`solveMetricLinearSystem()` 尚未运行的位置，并复用
  `ImageFrame::points`、`IntegrationBase::delta_q/jacobian`、`RIC[0]`，不改前端消息协议。

## 第一阶段：NEC gyro-bias（建议先实现）

### 1. 独立模块

新增：

- `vins_estimator/src/initial/stereo_nec_bias.h`
- `vins_estimator/src/initial/stereo_nec_bias.cpp`

模块输入为按时间排序的初始化帧、相邻帧 IMU 预积分、左相机到 IMU 的固定外参和初始
`bg`；输出为候选 `bg` 及诊断统计，不直接修改全局 estimator 状态。

建议的数据结构：

```cpp
struct StereoNecOptions {
    int max_frames;
    int min_tracks_per_pair;
    double min_parallax_px;
    double max_bias_norm;
    int max_iterations;
};

struct StereoNecStats {
    int selected_frames;
    int valid_pairs;
    int accepted_tracks;
    double initial_cost;
    double final_cost;
    double solve_time_ms;
};
```

求解函数必须是事务式接口：成功才返回候选 bias；失败不得重积分或污染
`all_image_frame`、`Bgs`。

### 2. 复用现有跨帧跟踪

Stereo-NEC 原实现的 `GyroscopeBiasOptimizer()` 会对相邻关键帧重新执行前后向
`calcOpticalFlowPyrLK()` 和 Fundamental Matrix RANSAC。这里不照搬：VINS 的
`FeatureFrameObservations` 已按 feature ID 保存左目时序跟踪，直接取两帧公共 ID，
将 `left.point.normalized()` 作为 bearing vector。

每对帧做以下筛选：

- 两帧都有有限、正深度方向的左目 bearing；
- 公共 track 数达到阈值；
- 中位视差/视线夹角达到阈值，剔除近纯旋转或静止退化帧对；
- 可选地使用现有前端跟踪质量及鲁棒损失，第一版不再跑一次 F-matrix RANSAC。

### 3. 五帧子窗口

保持 VINS 的 `WINDOW_SIZE=10` 不变；它同时服务滑窗后端，不能为 NEC 直接改成 5。
NEC 从当前初始化窗口均匀选择最多 5 帧，以获得比连续高频图像更充分的视差。两个选中
帧之间的旋转由每一段相邻预积分按顺序组成，每段都使用自己的 `O_R/O_BG` Jacobian 和
线性化 bias 修正；不能跳帧直接套用其中某一段预积分。

### 4. NEC 残差与求解

移植 Stereo-NEC `GyroScopeBiasEdgeFactor` 的数学部分，但做以下调整：

- 使用 VINS 的 double 精度和 Ceres；
- 明确 `RIC[0]` 的方向并用合成旋转测试验证 body/camera 变换，而不是复制变量名猜测；
- 优化变量是相对当前线性化点的 `delta_bg`，更新旋转采用
  `delta_q * Exp(J_bg * delta_bg)`，最终输出 `initial_bg + delta_bg`；
- 对闭式最小特征值计算中的 `acos` 输入做 `[-1, 1]` clamp，并检查退化矩阵、NaN、
  无残差块和 Ceres termination 状态；
- 对每个帧对按有效 track 数归一化，避免特征多的一对完全支配目标；
- 给 `delta_bg` 加合理 bound，并用 Huber/Cauchy loss 抑制错误 track。

### 5. 接入现有对齐和安全回退

调整 `MetricVisualIMUAlignment()` 的接口，使其接收 bias 求解模式或候选 NEC bias：

1. 当 `stereo_use_nec_bias=1` 时尝试 NEC；
2. 通过质量门控后，以 NEC 结果重积分全部初始化区间；
3. 运行现有 `solveMetricLinearSystem()` 求速度和重力；
4. 任一步失败则恢复原 bias 和预积分，调用现有 `solveMetricGyroscopeBias()`；
5. 只有完整初始化通过后，`stereoMetricInitialStructure()` 才提交 `Bgs/Rs/Ps/Vs`。

首版不直接用 IMU 旋转覆盖所有 PnP 旋转。NEC 的收益先作用于重积分和惯性对齐；待
NEC bias 的数值和坐标系经过测试后，再增加“以重积分链重建旋转”的独立开关，避免一次
提交混入两个变量。

### 6. 配置和日志

修改 `parameters.h/.cpp` 和双目 YAML，新增（默认关闭）：

```yaml
stereo_use_nec_bias: 0
stereo_nec_max_frames: 5
stereo_nec_min_tracks_per_pair: 15
stereo_nec_min_parallax_px: 1.0
stereo_nec_max_bias_norm: 0.5
stereo_nec_max_iterations: 10
```

约束：NEC 仅允许在 `num_of_cam=2`、`stereo_use_metric_init=1`、固定外参配置下启用。
日志至少输出 selected frames、valid pairs、tracks、初末 cost、bias、耗时和 fallback
原因，并接入现有 benchmark timing/CSV，便于评估嵌入式开销。

## 第二阶段：可选 3-DoF translation refinement

第一阶段在 EuRoC 上证明 NEC bias 稳定改善后，再新增
`stereo_use_translation_refinement`。实现应使用项目已有 Ceres 和投影模型：

- 固定 NEC/IMU 得到的每帧旋转；
- 固定或谨慎处理双目米制路标，以每帧 3 维平移为变量；
- 固定首帧平移消除 gauge freedom；
- 同时加入左目和右目重投影残差及现有 disparity geometry weight；
- 使用 5 帧小窗口、Huber loss、少量迭代，并在 cost/cheirality/inlier 门控失败时保留
  原 PnP 平移。

不要复制 Stereo-NEC 的 `VertexPose3DoF`、g2o edge 或 ORB-SLAM3 Map/KeyFrame 类型。
现项目已经依赖 Ceres，直接实现最小的 translation-only problem 更轻、更易测试。

## 文件级修改清单

- `vins_estimator/src/initial/stereo_nec_bias.{h,cpp}`：NEC 数据构造、残差和求解器。
- `vins_estimator/src/initial/initial_alignment.h`、`initial_aligment.cpp`：选择 NEC/旧解法、
  重积分和回退；保留现有文件名拼写以避免无关重命名。
- `vins_estimator/src/estimator.cpp`：传入选定帧/配置，记录诊断；第二阶段调用 3-DoF
  refinement。
- `vins_estimator/src/parameters.{h,cpp}`：配置读取、范围和依赖校验。
- `vins_estimator/CMakeLists.txt`：新增实现及单元测试 target。
- `config/euroc/*.yaml`：显式配置开关，单目配置保持关闭。
- `README.md`、benchmark 工具：记录流程、开关、fallback 和耗时指标。

## 测试与验收

单元测试：

- 合成 bearing + 已知 `bg`，验证 bias 可恢复且坐标系方向正确；
- 零 bias、非零 bias、带噪声/outlier、多帧对；
- track 不足、低视差、奇异矩阵、NaN、超限 bias 时拒绝并不修改输入状态；
- bias 更新后预积分旋转误差下降；
- 开关关闭时结果与当前实现一致；NEC 失败时结果与旧 bias fallback 一致；
- 第二阶段测试固定旋转下平移收敛、首帧 gauge 和失败不提交。

集成验收使用 EuRoC 至少 MH_01/MH_03/V1_01，并交错运行 baseline 与 NEC：

- 初始化成功率和初始化延迟不劣化；
- `bg` 与初始化旋转误差有稳定改善，而非仅单次 ATE 偶然改善；
- ATE/RPE、轨迹覆盖率和失败检测无回归；
- 报告 NEC 独立耗时、总初始化耗时、峰值 CPU/RSS；
- 默认配置关闭时保持完全兼容。

## 实施顺序

1. 增加纯数据构造与合成测试，确认相邻帧 bearing 和预积分坐标系。
2. 实现 NEC cost 与候选 bias 求解，完成退化检测和数值保护。
3. 接入 `MetricVisualIMUAlignment()` 的事务式重积分/fallback。
4. 增加配置、日志和 benchmark 字段，在 EuRoC 做 baseline/NEC 消融。
5. 通过第一阶段验收后，再实现并单独消融 3-DoF translation refinement。
