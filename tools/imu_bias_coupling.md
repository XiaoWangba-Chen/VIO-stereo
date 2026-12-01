# EuRoC 加速度计零偏与姿态误差耦合分析

## 记录后端状态

重新编译 `vins_estimator` 后，每次 `optimization()` 回写状态（`double2vector()`）时追加一行到配置 `output_path` 下的 `imu_states.csv`。记录发生在边缘化及 `slideWindow()` 之前，包括初始化成功后的首次优化。代码只读取状态并写文件，不修改残差、参数、求解器、初始化或滑窗逻辑。同步文件 I/O 有少量开销，因此运行耗时基准需单独考虑该开销。

可在 OpenCV YAML 中设置：

```yaml
imu_state_csv: "/absolute/path/imu_states.csv"
```

省略该配置时默认开启；设置 `imu_state_csv: ""` 关闭。父目录必须存在。读取配置时会清空该文件；每个算法版本/每次运行应使用不同输出目录。写入失败会通过 ROS 错误日志报告，不阻止估计器运行。

字段：

| 字段 | 含义 |
| --- | --- |
| `timestamp_ns` | `image_timestamp_ns + round(td_input_s * 1e9)`，状态所对应的 IMU 时刻 |
| `image_timestamp_ns` | 最新状态 `Headers[WINDOW_SIZE]` 的整数纳秒时间戳 |
| `td_input_s` / `td_optimized_s` | 本帧 IMU 积分前 / 优化后的时间偏移，单位秒 |
| `segment` | `clearState()` 后递增的世界系编号，防止混合重启前后的状态 |
| `rotation_convention` | 固定为 `IMU_to_world` |
| `q_w,q_x,q_y,q_z` | `Rs[WINDOW_SIZE]` 的单位四元数，IMU → VINS 世界系 |
| `ba_x,ba_y,ba_z` | `Bas[WINDOW_SIZE]`，IMU 坐标系，m/s² |
| `bg_x,bg_y,bg_z` | `Bgs[WINDOW_SIZE]`，IMU 坐标系，rad/s |
| `g_vins_x,g_vins_y,g_vins_z` | IMU 残差实际使用的 `G`，VINS 世界系，m/s² |
| `solver_usable` | Ceres `IsSolutionUsable()`，分析时剔除为 0 的行 |

日志保存每次求解回写的状态，包含之后可能被 `failureDetection()` 判定失败的末帧。`solver_usable=1` 只表示 Ceres 解可用，不保证估计准确。初始化失败而没有执行后端优化时不记录。默认 EuRoC 双目配置固定 `td=0`；若在线估计 `td`，应使用保存的输入偏移，不能用优化后的偏移替换本帧积分时刻。VINS 内部积分仍使用原来的 double 秒，整数日志避免进一步丢失原始图像时间精度，不改变其数值积分行为。

## 运行分析

依赖 Python 3、NumPy、SciPy、Matplotlib。可在独立虚拟环境安装：

```bash
python3 -m venv /tmp/vins-coupling-env
/tmp/vins-coupling-env/bin/pip install -r tools/requirements-imu-coupling.txt
```

在 `VINS-Mono` 目录运行单版本：

```bash
python3 tools/analyze_imu_bias_coupling.py \
  --gt datasets/MH_03_medium/mav0/state_groundtruth_estimate0/data.csv \
  --run stereo=/path/to/stereo/imu_states.csv \
  --output /path/to/analysis \
  --gt-gravity 0 0 9.81007
```

比较多个版本，只需重复 `--run`：

```bash
python3 tools/analyze_imu_bias_coupling.py \
  --gt datasets/MH_03_medium/mav0/state_groundtruth_estimate0/data.csv \
  --run baseline=/path/to/baseline/imu_states.csv \
  --run modified=/path/to/modified/imu_states.csv \
  --output /path/to/comparison --gt-gravity 0 0 9.81007
```

各版本必须使用同一序列、同一 IMU 坐标系。脚本使用所有版本和 GT 的共同时间区间，在统一的 0.05 秒网格上评估（`--step` 可改）。GT 和 VINS 姿态均采用 SLERP；bias 用线性插值。先对整数纳秒做差，再转换为相对秒，避免 epoch 浮点数造成时间精度损失。禁止外推，超过 `--max-gt-gap`（默认 0.02 秒）或 `--max-est-gap`（默认 0.25 秒）的插值区间会共同剔除；恰好命中有效数据行时不受相邻缺口影响。多版本统计使用完全相同的保留时间戳。

若包含重启状态段，必须选择，例如 `--segment baseline=1 --segment modified=2`。不会自动拼接不同世界系。额外已知时间偏移用 `--time-offset baseline=0.003`，表示在已记录的 IMU 状态时刻上再加 3 ms；不要重复加入 `td`。脚本不通过优化时间偏移来降低误差。EuRoC 官方说明传感器与运动 GT 同步存在限制，见[数据集说明](https://projects.asl.ethz.ch/datasets/euroc-mav/)。

## 姿态和重力约定

当前估计器通过 `Rs * (a_meas - ba) - G` 在世界系传播加速度，因此 `Rs` 是 IMU → 世界系。EuRoC `q_RS` 表示传感器 IMU S → 参考世界 R。读取列名后按 SciPy 的 `[x,y,z,w]` 顺序构造旋转；CSV 中的 `[w,x,y,z]` 不会直接传给 SciPy。若 GT 和 `imu0` 的伴随 `sensor.yaml` 均存在，脚本会检查两者 `T_BS` 的旋转一致；不一致时拒绝直接分析，要求先转换到同一个 IMU 坐标系。元数据不完整时明确记录未完成该检查。需要 finite 单位四元数，容差 0.01；归一化后插值。

`A` 表示 VINS 世界系 → GT 世界系。默认 `--alignment yaw` 仅拟合绕 GT 重力轴的固定航向，保留倾斜误差；默认用共同评估区间拟合。`--alignment-seconds 5` 可只用开头 5 秒拟合。已知世界系一致可用 `identity`。`so3` 拟合完整固定旋转，适合世界系之间确有固定倾斜的情况，但会吸收固定倾斜误差，统计结果必须连同该对齐方式一起报告。

脚本计算：

```text
R_est_GTworld = A R_est_VINSworld
R_GT_VINSworld = Aᵀ R_GT_GTworld
g_VINSworld = Aᵀ g_GTworld
Δg = (R_est_GTworldᵀ - R_GT_GTworldᵀ) g_GTworld
   = (R_est_VINSworldᵀ - R_GT_VINSworldᵀ) g_VINSworld
```

`--gt-gravity` 默认 `[0,0,+9.81]` m/s²，采用与 VINS 一致的**正向重力补偿向量**，与物理重力加速度相反。EuRoC 世界系假定 Z 向上；若使用其他 GT 世界系，必须显式提供该世界系中的向量。复现实验应使用配置中的 `g_norm`，如 `9.81007`。脚本另外报告日志 `G` 与转换后重力的差，便于发现配置幅值或坐标约定错误。若要用物理重力定义的公式，设置 `--gravity-convention physical`（默认向量随之改为 `[0,0,-9.81]`），或同时显式传入 `--gt-gravity 0 0 -9.81007`。`Δg` 的符号随之改变，一致性指标会自动使用物理重力约定的期望符号。不要只改变向量符号而保留不一致的约定标签。

bias 和重力投影都表达在同一个 IMU 坐标系，**不旋转 bias**。默认图画 X/Y 两轴，每轴固定颜色：实线为零偏，虚线为重力投影差；上图为原始估计 bias，有参考时下图为 `ba_est - ba_ref`。Z 轴包含在统计和逐样本 CSV 中。

## 参考零偏来源

默认 `--bias-reference auto`：EuRoC CSV 有完整、有限的 `b_a_RS_S_*` 列时，使用该列作为**数据集估计参考**，状态标为 `dataset_estimated_reference`；没有这些列时标为 `unavailable`。MH_03 的伴随 `sensor.yaml` 明确说明该参考来自 Leica 位置和 IMU 的非线性批量优化，姿态仅由 IMU 约束；其姿态 RMSE 也不是对独立姿态测量的绝对准确度评估。脚本会将可用的伴随传感器元数据原文和路径写入 `metadata.json`。数据集名 `state_groundtruth_estimate0` 及其 bias 列不应被解释为独立测量的真实 bias。参考文件绝对路径、列名和官方数据集链接会写入统计和元数据。GT 的 `b_w_RS_S_*` 若可用，也会读取并保存到逐样本结果。

- `--bias-reference none`：只画原始 bias 与重力投影，bias 参考误差及一致性统计为 NaN，不生成扣除参考的曲线。
- `--bias-reference euroc`：强制使用数据集 bias 列，缺列时明确报错。
- `--bias-reference constant --reference-ba BX BY BZ --reference-source "标定方法、文件及日期"`：使用有来源的常数 IMU bias。
- `--bias-reference csv --reference-csv /path/ref.csv --reference-source "来源"`：使用外部 `timestamp_ns,ba_x,ba_y,ba_z` 时间序列，单位为 m/s²，时间为同一 EuRoC 时钟，坐标为同一 IMU S；默认参考质量为 `estimated_reference`。

外部参考可加 `--reference-quality calibrated`，表示用户确认的独立标定来源；该参数不会自动证明标定准确。没有参考时不会假定 bias 为零，也不会从待评估的估计结果中拟合一个常数来冒充真值。所有 RMSE 统一命名为“相对参考误差”，不能仅凭 EuRoC 估计参考声称真实零偏估计误差。

## 输出及指标

- `NAME_coupling.png`：原始 bias/重力投影，以及有参考时的扣除参考对比图。
- `NAME_samples.csv`：共同时间戳、姿态角误差、三轴估计 bias、重力投影差、参考 bias 和相对参考误差；缺少参考填 NaN。
- `statistics.csv`：每版本一行，包含样本数、剔除数、对齐方式、来源和各项 RMSE。
- `metadata.json`：输入文件、时间窗口、阈值、采样步长、每版本的对齐四元数 `[x,y,z,w]`、世界系重力和已知时间偏移。
- `comparison.png`：多版本的姿态、重力投影及有参考时的 bias 误差 RMSE 对比。

姿态误差为 `Log(R_GTᵀ R_est_aligned)` 的旋转角，姿态 RMSE 单位 deg。每轴 RMSE 为 `sqrt(mean(e_axis²))`，向量 RMSE 为 `sqrt(mean(||e||²))`，单位 m/s²；不是三个轴的平均 RMSE。

一致性输出三轴 Pearson 相关、零截距最小二乘斜率（`δba ≈ slope Δg`）、`δba - s Δg` 的各轴及向量 RMSE、展平向量原始余弦和期望符号余弦，以及 `||δba - s Δg|| / ||δba||`。`s` 在正向补偿重力约定下为 -1，在物理重力约定下为 +1，并写入统计/元数据的 `coupling_expected_sign`。原始 Pearson、斜率和余弦保留符号，不为了看起来相符而自动翻转；`consistency_expected_cosine` 单独报告乘以期望符号后的余弦。常数序列的相关系数、零范数的余弦/归一化指标为 NaN。采用正向重力补偿约定时，由 `ba_est = a_meas - R_estᵀ (a_world + G)` 可得准静态下 `δba ≈ -Δg`；采用物理重力向量时对应 `δba ≈ +Δg`。运动加速度、其他模型误差、参考误差也会影响 bias。高相关不等于证明误差因果关系；不应为了得到更高指标自动反转符号或去均值。

验证：

```bash
python3 tools/test_imu_bias_coupling.py
```

测试使用明确的合成数据，覆盖 SLERP、四元数符号、纳秒精度、航向/完整旋转对齐、重力变换、误差符号、缺口、重启段、缺失参考、外部参考来源及多版本 PNG/CSV 输出，不将合成曲线称为 EuRoC 实测结果。
