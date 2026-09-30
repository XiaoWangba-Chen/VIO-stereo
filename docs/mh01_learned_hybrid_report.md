# MH01 SuperPoint/LightGlue 混合前端实验报告

## 结论

推荐采用 **启动/退化状态 SuperPoint 补点 + 常规 LK 跟踪 + LK 亚像素精化 +
LightGlue 仅救援**，不采用每个发布帧持续以 SuperPoint 替代 GFTT。

最终门控版本在 MH01 三次交错重复实验中的中位数结果：

| 指标 | KLT baseline | learned hybrid v2 | 变化 |
|---|---:|---:|---:|
| ATE SE(3) RMSE | 0.071119 m | 0.050000 m | **-29.70%** |
| 1 s 平移 RPE RMSE | 0.016769 m | 0.015751 m | **-6.07%** |
| 1 s 旋转 RPE RMSE | 0.004128 rad | 0.003886 rad | **-5.84%** |
| Sim(3) scale | 1.009819 | 1.004566 | 尺度偏差减小 |
| 稳定轨迹覆盖率 | 91.61% | 98.67% | **+7.06 pct** |
| 初始化延迟 | 14.3 s | 1.3 s | **-90.91%** |
| estimator failure/reboot | 1 / 1 | 0 / 0 | **消除** |
| E2E P95 | 65.67 ms | 65.24 ms | -0.67% |
| VINS CPU mean | 155.89% | 156.20% | +0.20% |
| RSS peak | 225.23 MiB | 248.01 MiB | +22.77 MiB |
| dropped frames | 0 | 0 | 不变 |

三次 learned-hybrid ATE 分别为 0.0499995、0.0500105、0.0498407 m，
IQR 为 0.0000849 m；改善远大于组内波动。三次均无重置，baseline 三次均重置一次。

## 实验范围

- 数据集：EuRoC `MH_01_easy`，双目 + IMU。
- 输入：3682 对图像、36820 条 IMU；原速 `1.0x` 回放。
- 发布：1839 个前端帧、1838 个后端帧。
- 每组 3 次，顺序为 baseline/hybrid/hybrid/baseline/baseline/hybrid。
- ROS Noetic Release 构建；运行容器限制为 3 CPU、6 GiB RAM。
- SuperPoint：原分辨率、最多 256 点。
- LightGlue：SuperPoint 权重、6 层、阈值 0.1、关闭 width pruning。
- 两组均使用相同的现有双目深度初始化、右目因子和后端配置。

完整原始结果位于：

- `outputs/euroc_eval/MH_01_learned_hybrid_v2/`
- `outputs/euroc_eval/MH_01_learned_hybrid_v1_full_sp/`

## 实现

### 数据接口

新增 `LearnedFrameResult`，包含当前 SuperPoint 点和上一帧到当前帧的 LightGlue 匹配。
跟踪融合与推理运行时解耦；当前评测使用时间戳索引的二进制缓存，以保证两组收到完全
相同的学习特征并排除在线推理调度抖动。缓存有 magic、版本、尺寸、数量上限、有限数检查
和重复时间戳检查。

### SuperPoint 补点

最终 v2 策略只在下列条件之一成立时使用 SuperPoint 候选：

1. tracker 启动后的前 320 个图像帧；
2. 活跃轨迹少于 75。

候选按 SuperPoint score 排序，继续遵守原有 mask、`MIN_DIST`、边界和 `MAX_CNT`。
加入 tracker 前执行 5×5 `cornerSubPix`，最终传给 VINS 的仍是亚像素坐标。
不足部分继续由 GFTT 补充。

v2 每次运行实际增加约 3056 个 SuperPoint 新点，分布在 162 个图像帧；稳定飞行段
`learned_added=0`，回到原 GFTT/LK 路径。

### LightGlue 救援

当 KLT survival 低于 0.72 或活跃轨迹少于 75 时才允许救援。匹配必须：

- LightGlue score 不低于 0.1；
- 上一帧 SuperPoint 与原轨迹在 3 px 内唯一关联；
- feature ID 当前尚未由 KLT 保留；
- LightGlue 位置经 15×15 LK 亚像素精化；
- 前后向 LK 误差不超过 1 px；
- 最终继续经过原有 Fundamental Matrix RANSAC。

MH01 的 KLT 本身很稳定，三次 v2 中 `learned_recovered=0`。因此本报告证明的是
SuperPoint 启动/退化补点策略的收益，**不能声称 MH01 已证明 LightGlue 救援有效**。
LightGlue 救援应在 MH04/MH05、V1_03/V2_03 或实机模糊/曝光突变数据上继续验证。

## 两版消融

### v1：持续 SuperPoint 补点，不采用

v1 在所有发布帧都优先用 SuperPoint 替代 GFTT：

- 重置从 1 次降至 0，覆盖率升至 98.67%；
- 但 ATE 从 0.07110 m 恶化到 0.10509 m（约 +47.8%）；
- 旋转 RPE 从 0.004128 rad 恶化到 0.004841 rad（约 +17.3%）。

这说明“匹配点更现代/更多”不等于 VIO 精度更高。持续替换会缩短或扰动长轨迹，
SuperPoint 原始位置也不应未经亚像素精化直接进入后端。

### v2：启动/退化门控 + 亚像素精化，采用

v2 保留了 v1 的快速初始化和无重置优势，同时让稳定段回到 LK/GFTT，ATE 和两项 RPE
均优于 baseline。它符合小型 SoC 的按需计算原则，也是本分支的默认推荐参数。

## 性能与 SoC 判断

在开发机 RTX 4060 Laptop GPU 上对全部 3682 帧实测：

| 模块 | P50 | P95 |
|---|---:|---:|
| SuperPoint，原图，256 点 | 11.28 ms | 11.63 ms |
| LightGlue，6 层，256 点 | 3.69 ms | 4.38 ms |

这是独立 CUDA 推理时间。ROS 精度实验使用预计算缓存，所以 comparison 中的
`feature_tracking_ms` **不包含上述约 15 ms 在线网络推理**。

面向机载 SoC 的建议调度：

- LK 保持每帧运行；
- 启动期只在 10 Hz 发布帧运行 SuperPoint，而非每个 20/30 Hz 相机帧；
- 初始化稳定后停止周期性 SuperPoint，仅在健康度下降时触发；
- LightGlue 只在 rescue 条件成立时运行；MH01 正常飞行不应消耗 LightGlue 功耗；
- 推理队列容量为 1，过期任务覆盖，超时自动退回 LK；
- CUDA SoC 使用 TensorRT FP16；NPU SoC 优先部署 SuperPoint，LightGlue 需确认 attention
  算子支持，否则用 mutual-nearest-neighbor 描述子匹配降级。

按当前 GPU 实测，启动期单次 SuperPoint+LightGlue 约 15 ms；若以 10 Hz 运行，平均 GPU
工作占空明显低于逐帧 30 Hz。稳定期只使用 LK，因此不会把持续神经网络功耗带入整个航程。

## 限制

1. 当前分支实现并验证了 tracker 融合、缓存 provider、失败回退和评测流程；在线
   TensorRT/NPU provider 尚未在目标 SoC 上实现和测量。
2. 缓存常驻使 RSS 增加约 22.8 MiB；这不是 TensorRT engine 的显存占用估计。
3. 只有 MH01，不能推广到所有 EuRoC 或真实无人机环境。
4. baseline 在 MH01 固定发生一次早期重置，而 v2 无重置，因此两组稳定轨迹覆盖范围不同；
   报告同时给出 RPE、尺度和完整性，避免只用一个 ATE 数字解释结果。
5. SuperPoint 代码及预训练权重许可证比 LightGlue 的 Apache-2.0 更严格，产品化前需审核。

## 后续准入条件

下一步应在 MH03、MH04、MH05、V1_03、V2_03 和实机数据运行相同三次交错实验。
只有满足以下条件才应继续实现在线 SoC provider：

- 困难序列重置数减少；
- 普通序列 ATE 不恶化超过 5%；
- 多序列 ATE/RPE 中位数改善；
- 在线推理后的 E2E P95 小于 100 ms且无持续掉帧；
- 热稳定功耗模式下运行不少于 15 分钟；
- learned timeout/OOM 时能够无重启退回 LK。
