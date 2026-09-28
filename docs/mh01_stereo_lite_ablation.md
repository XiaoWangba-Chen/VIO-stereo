# MH01 stereo-lite progressive ablation

## Protocol

- Dataset: EuRoC `MH_01_easy`, stereo + IMU, real-time playback (`1.0x`).
- Build: ROS Noetic, Release (`-O3 -DNDEBUG`).
- Repetitions: three per group, counterbalanced order. Tables report the median.
- Groups are cumulative: `baseline`, `grid`, `on_demand`, `imu`.
- The container was limited to four CPU cores and 6 GiB RAM for every run.
- Every run produced 3682 ordered stereo pairs, 1839 published feature frames and
  1838 backend frames. There were no dropped frames, sync overflows, solver
  failures or tracker restarts.
- Every run had one estimator failure/reboot and two successful initializations.
  Since a reboot appends a new local coordinate system to the same trajectory,
  accuracy is evaluated on the final continuous segment after the largest reset
  discontinuity. The reboot is still counted as a robustness failure.

## Accuracy and robustness

| Group | ATE SE(3) RMSE [m] | RPE trans. 1 s [m] | RPE rot. 1 s [rad] | Sim(3) scale | Stable coverage | Resets |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 0.0615 | 0.01660 | 0.003907 | 1.00721 | 91.50% | 1 |
| + Grid/quality | 0.1562 | 0.01744 | 0.003985 | 1.00039 | 93.40% | 1 |
| + on-demand stereo | 0.1697 | 0.02103 | 0.003964 | 0.99555 | 93.40% | 1 |
| + IMU-guided KLT | 0.1340 | 0.02212 | 0.003900 | 1.00010 | 91.66% | 1 |

The three-run ATE IQR values were 0.00212 m, 0.000071 m, 0.000036 m and
0.000012 m respectively. The changes are therefore much larger than run-to-run
variation on this machine.

## Efficiency

| Group | Stereo ms/image | Backend ms | E2E P95 [ms] | E2E P99 [ms] | CPU mean | RSS peak [MiB] | Capacity [FPS] |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 2.502 | 29.984 | 65.20 | 70.86 | 158.2% | 223.8 | 24.07 |
| + Grid/quality | 2.519 | 26.258 | 62.70 | 68.19 | 154.7% | 222.7 | 25.30 |
| + on-demand stereo | 0.446 | 22.980 | 55.51 | 63.05 | 92.2% | 220.7 | 29.10 |
| + IMU-guided KLT | 0.495 | 23.920 | 57.82 | 66.10 | 99.2% | 222.7 | 27.52 |

Relative to the preceding group, on-demand stereo reduced stereo work per image
by 82.3%, mean CPU by 40.4%, backend time by 12.5%, and E2E P95 by 11.5%.
IMU guidance then added 7.6% CPU and 4.2% E2E P95.

## Frontend and backend quality

| Group | Track age [frames] | RANSAC inliers | KLT survival | Grid entropy | Right participation | Right residuals | Optimized features |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 85.77 | 95.96% | 98.32% | 0.9436 | 100.0% | 886.4 | 189.8 |
| + Grid/quality | 73.39 | 93.65% | 98.54% | 0.9384 | 100.0% | 774.0 | 172.6 |
| + on-demand stereo | 73.39 | 93.65% | 98.54% | 0.9384 | 31.38% | 369.6 | 172.4 |
| + IMU-guided KLT | 73.32 | 93.65% | 98.52% | 0.9369 | 31.64% | 368.0 | 171.6 |

On-demand stereo increased the stereo acceptance ratio from 67.30% to 71.82%,
while reducing right-camera residuals by 52.2%. Grid/quality pruning removed
about 2685 tracks per run and made the backend smaller, but on MH01 it also
reduced track age, RANSAC inlier ratio and measured spatial entropy.

## Interpretation

1. **On-demand stereo has the strongest lightweight value.** It gives the only
   large, consistent CPU and latency reduction. Its accuracy cost relative to
   the Grid group is measurable: ATE +8.7% and translation RPE +20.6%.
2. **IMU-guided KLT is conditionally useful.** Relative to on-demand stereo it
   recovers 21.0% of ATE and slightly improves rotation RPE, but translation RPE
   worsens 5.2% and CPU rises 7.6%. It should remain independently switchable.
3. **The current Grid + quality bundle is not justified by MH01 accuracy.** It
   reduces backend load, but ATE rises from 0.0615 m to 0.1562 m and its intended
   frontend quality indicators do not improve. Grid and backend pruning should
   be separated in the next ablation, with less aggressive quotas/strikes.
4. **No group improved reset robustness.** All twelve runs reset once near the
   beginning. Initialization/failure detection needs its own investigation
   before claiming an end-to-end robustness improvement.

GPU and power are not reported: this OpenCV/Ceres path used no GPU, and a
repeatable package-power sensor was not available in the test environment.

Raw reports and plots are under
`outputs/euroc_eval/MH_01_stereo_lite_progressive_v3/`.
