# LAB-001 Virtual Strings

基于 MediaPipe Hand Landmarker 的全屏 AR 虚拟弦乐器（独立实验，不属于 visionDev 主线）。

双手捏合拉出琴弦、单手拖动端点改长度/音高、任意一只手的食指拨弦发声。
本实验只验证手部感知与交互闭环，**不包含**脸部/身体感知、LLM、云端推理、三维锚点。

> 任务书：`../LAB-001.md`、`../LAB-001-R02.md`、`../LAB-001-R04.md`（R04 取代 R03）
> 实验报告：`../LAB-001-REPORT.md`（R02 见 §12，R04 见 §13）

---

## 1. 环境

已实测组合（macOS 14.7.6 / Intel x86_64 / CPython 3.12.11）：

| 组件 | 版本 |
|---|---|
| Python | 3.12.11（conda env `vision-lab001`） |
| mediapipe | 0.10.21（`macosx_11_0_x86_64` wheel） |
| numpy | 1.26.4（mediapipe 要求 `<2`） |
| opencv-contrib-python | 4.11.0.86（由 mediapipe 带入） |
| sounddevice | 0.5.5 |
| PyYAML | 6.0.3 |
| pytest | 8.4.2 |

### 为什么不用 `vision-dev` 环境

`vision-dev` 是 **Python 3.13.5 + numpy 2.4.6 + protobuf 7.35.0**，与本实验互斥：

```text
$ conda activate vision-dev && pip install --dry-run mediapipe==0.10.21
ERROR: Could not find a version that satisfies the requirement mediapipe==0.10.21 (from versions: none)
```

- mediapipe **0.10.21 是最后一个提供 macOS x86_64 wheel 的版本**（cp39–cp312，无 cp313）；
  0.10.30 及 1.x 的 macOS wheel 只有 `arm64`，本机是 Intel。
- 它要求 `numpy<2`、`protobuf<5`，而 vision-dev 是 numpy 2.4 / protobuf 7.35。

强行装入 vision-dev 需要把主环境降到 Python 3.12 并降级 numpy/protobuf/opencv，会破坏 visionDev 主线，
因此本实验使用同一套 conda 下的独立环境，**vision-dev 未做任何改动**。

### 创建环境

```bash
conda create -y -n vision-lab001 python=3.12
conda activate vision-lab001
pip install -r requirements.txt
```

## 2. 获取模型

```bash
python scripts/fetch_model.py
```

- URL: `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task`
- 大小: `7,819,105` bytes
- SHA-256: `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1`
- 来源页面: <https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker#models>

`models/`、`logs/`、`.venv/`、`assets/`（下载的验证用图片）都不进版本控制。

## 3. 启动

```bash
conda activate vision-lab001
python main.py
```

无窗口自检（只测时序，不开 GUI）：

```bash
python main.py --no-window --seconds 20 --json-out logs/perf.json
```

其他诊断脚本：

```bash
python scripts/verify_audio.py        # 真实音频设备自检（会出声 ~2 秒）
python scripts/verify_model_image.py  # 用真实手部照片验证模型/左右手语义
python scripts/verify_model_replay.py --record /tmp/lm.jsonl  # 真实模型 → 记录 landmark
python scripts/replay_landmarks.py --recording /tmp/lm.jsonl --seed-string 0.28  # 离线复现
python scripts/calibrate_pinch.py    # 真人捏合标定（全英文提示，等手出现后自动开始，~60 s）
python scripts/replay_landmarks.py --synthetic        # 合成回放：生产逻辑的确定性复现
python scripts/render_fixtures.py --perf              # 合成视觉参考帧 + 渲染耗时
python scripts/profile_loop.py 150    # 逐阶段耗时分解
python -m pytest tests -q             # 78 个自动化测试
```

## 4. 操作

| 键 | 作用 |
|---|---|
| F | 全屏切换 |
| 1 / 3 / 5 | 振动波线模式：单线 / 三线（默认）/ 五线 |
| G | 强光晕 / 弱光晕切换 |
| D | 调试层切换（关节编号、相位、`pinch_strength` 与强度条、原始/滤波比值、测量空间、证据数、valid/reason、速度） |
| H | 手部骨架切换（默认开；关闭后仍显示拇指/食指与指针标记） |
| C | 清除全部琴弦 + 取消进行中的创建/编辑 |
| Z | 撤销最近创建且仍存在的琴弦 |
| M | 静音/恢复 |
| ESC | 退出并释放摄像头与音频 |

交互语义：

1. **创建**：双手同时捏合（拇指尖-食指尖）→ 两根手指中点成为两个端点，随机取一次颜色；任一只手主动松开即提交，小于最小弦长则取消。提交后双手必须都松开过，才会重新武装。
2. **编辑**：任意一只手在已有端点附近（`capture_radius`）产生新的捏合事件 → 捕获最近的空闲端点；拖动只移动该端点，低于最小长度则保留上次有效位置。
3. **拨弦**：未捏合、未占用的一只手的**食指**从上帧到本帧的移动线段必须**真正穿越**静止的琴弦线段；力度取相对琴弦的法向速度。
4. 捕获端点优先于创建；本版一次只有一条弦的一个端点被编辑，编辑中的弦不响应拨弦。

捏合判定使用**原始比值的证据计数**，窗口是**时间**而非帧数（低帧率不会把延迟拖长）：

* 进入：最近 `enter_window_s=0.20 s` 内 ≥`enter_min_samples=3` 个有效样本，其中 ≥`enter_fraction=0.75`
  低于 `pinch_enter`；
* 退出：最近 `exit_window_s=0.10 s` 内 ≥2 个样本，其中 ≥60% 高于 `pinch_exit`；
* 年龄 > `max_sample_gap_s=0.15 s` 的样本不参与（断点不能提供过期证据）。

`pinch_strength`（0..1 几何接近度 + EMA 平滑）**只用于观测与调试**，不参与创建/释放判定。
中位数同样只用于显示。若捏合事件恰好落在几何短暂不可用的那一帧，它会作为**有界意图**
（`pending_timeout_s=0.6`）保留，在下一个可用帧被消费一次；release / 丢失超时 / 身份歧义会取消它。
拇指-食指之间是**虚线**测量引导线（灰=张开、琥珀=闭合、绿=已判定、无效则不画），与琴弦明显区分。

## 5. 参数（`config.yaml`）

所有阈值都集中在 `config.yaml`，代码里没有魔法数字。关键默认值与理由：

| 参数 | 值 | 理由 |
|---|---|---|
| `gesture.pinch_enter` / `pinch_exit` | 0.18 / 0.32 | 拇指-食指距离 ÷ 手掌尺度（腕点→中指 MCP）。**原值 0.40/0.62 在真机试用中过松**（指尖还没相触就判定捏合），已按实测收紧：真人标定中真正相触时比值低至 0.136，张开手 ≥0.599 |
| `gesture.enter_window` / `enter_evidence` | 5 / 4 | 进入捏合的证据计数：最近 5 个**原始**样本中 ≥4 个 < `pinch_enter`。原始比值抖动极大（手掌 ~40 px 时指尖 5 px 抖动即让比值跳 ~0.12），因此用计数而不是平滑值 —— "手指没并拢却判为捏住"就是抖动造的假阳性 |
| `gesture.exit_window` / `exit_evidence` | 3 / 2 | 退出捏合用短窗，松手更快（~70 ms） |
| `gesture.warmup_samples` | 2 | 手出现后先积累样本，避免首帧就判定 |
| `gesture.pending_timeout_s` | 0.6 | 未被消费的捏合意图上限，防止"迟到的意图"误触发 |
| `gesture.pinch_space` | `screen2d` | 测量空间：`screen2d` 用图像距离；`world3d` 用模型的三维度量 landmark（手掌分母是真实长度，不受手指朝向镜头的透视压缩影响）。两者都记录在标定日志里，可按数据切换 |
| `gesture.min_detection_score` | 0.65 | 实测：一张 0.58 分的低置信度图给出了 0.35 的捏合比值（幻影捏合），因此低分观测一律丢弃 |
| `gesture.min_separation_for_identity` | 0.03 | 双手靠近到无法相信 handedness 时暂停交互；必须小于 `min_string_len`，否则最短弦创建会被误判成"交叉" |
| `gesture.grace_s` | 0.60 | 丢失宽限期，超时后取消创建 / 释放编辑占用 |
| `interaction.capture_radius` | 0.055 | 端点捕获半径（画面宽度单位） |
| `interaction.min_string_len` | 0.06 | 最短有效弦长 ≈ 屏幕宽度 6% |
| `interaction.max_strings` | 16 | 规格要求 ≥10 |
| `interaction.pluck_speed_floor/ceil` | 0.20 / 3.50 | 法向速度 → 力度 0..1 的映射区间 |
| `interaction.rearm_distance` / `rearm_time_s` | 0.02 / 0.06 | 拨弦后必须离开琴弦足够远、且过了最短时间才重新武装 |
| `interaction.max_frame_dt` | 0.20 | 超过此帧间隔不做任何运动积分（不跨越长间隔连线） |
| `strings.golden_angle` / `color_saturation` / `color_value` | 137.508 / 0.95 / 1.0 | 随机起始色相 + 黄金角步进；前 10 条弦两两色相间隔 >12°、相邻 >60° |
| `strings.freq_k` / `freq_min` / `freq_max` | 80 / 80 / 1200 | `f = clamp(k / L, 80, 1200)`，L 为按画面宽度归一化的欧氏长度：满宽弦 = 80 Hz |
| `vibration.heavy_amplitude_px` / `light_amplitude_px` | 14 / 4 | 720p 下重拨/轻拨的中段振幅，另受 `≤0.22·弦长` 约束 |
| `vibration.decay` / `freq_divisor` / `fps_cap_ratio` | 3.2 / 90 / 0.30 | 视觉包络与可视频率：`clamp(f/90, 3, 10) Hz` 且 `≤0.3·FPS`，与音频解耦以防混叠 |
| `vibration.line_mode` | 3 | 默认三条波线（`1/3/5` 键切换，`live_line_budget` 之外的弦自动降为单线） |
| `vibration.px_per_cycle` / `cycles_min` / `cycles_max` | 19 / 4 / 26 | 空间密度由屏幕长度推导（300 px 弦 ≈ 16 周期），采样点 ≥6/周期以避免空间混叠 |
| `vibration.subline_phase_step` | 2.20 rad | 子波线相位差 ≈0.35 个空间周期；1.15 rad 只有 2%，三条线会重叠成一条粗线 |
| `vibration.carrier2_weight` | 0.42 | 双倍周期副载波 → ECG 式拍频，而不是单正弦摆动 |
| `vibration.glow_inner_px` / `glow_outer_px` | 4 / 9 | 双层光晕（σ 1.4 / 4.2）；强度预乘进 1/3 分辨率缓冲后饱和相加 |
| `vibration.glow_strength` / `glow_strength_weak` | 1.15 / 0.55 | `G` 键切换的强/弱光晕档位 |
| `vibration.trails` / `trail_phase_divisor` | 4 / 5 | 残影条数与相位间隔（按可视周期的 1/5，而非固定毫秒，否则拖影重叠成一条粗线） |
| `vibration.glow_downscale` | 3 | 光晕缓冲 1/3 分辨率 + 局部模糊（10 条同时振动 224 ms → 12 ms） |
| `audio.max_voices` | 24 | 有界复音，超出时抢占最旧 voice 并计数 |

坐标系只有一套：**world unit = 屏幕像素 ÷ 屏幕宽度**（y 预先乘以宽高比），
因此所有距离/阈值都是"宽度的百分比"，窗口大小变化不影响几何，音高也不会因拉伸而漂移。

## 6. 结构

```text
main.py                 # 主循环、窗口/键盘、统计与指标输出
config.yaml             # 全部可调参数
src/camera.py           # 采集 + 唯一的 裁剪/镜像/缩放 变换
src/hand_tracker.py     # MediaPipe Tasks Hand Landmarker（VIDEO 模式，严格递增 ms）
src/hand_motion.py      # 手部身份连续性、丢失/恢复、速度、每手状态
src/gesture.py          # 捏合迟滞 + 去抖（每只手独立）
src/string_engine.py    # 创建/编辑/拨弦仲裁、占用、防抖、撤销
src/collision.py        # 线段穿越、法向速度、距离
src/vibration.py        # 阻尼振动（两端严格固定）
src/audio.py            # Karplus-Strong 合成 + 非阻塞 sounddevice 输出
src/renderer.py         # 发光琴弦、端点、指尖标记、HUD
src/telemetry.py        # 结构化 JSONL 事件（有界队列，音频线程不写）
tests/                  # 78 个测试（无摄像头/无声卡依赖）
scripts/                # 模型下载与三个诊断脚本
```

关键不变量：

- 镜像只做一次：相机帧 → 居中裁剪 → 镜像 → 该画布既是显示内容，也是模型输入；
  landmark 因此直接在显示坐标系里，渲染不再镜像。
- 视觉振动是 `sin(pi*u)` 位移，两端恒为 0，碰撞始终用静止基准线段。
- 音频回调只从 `SynthEngine.render()` 取样本；拨弦只是入队，不同步播放整段声音。

## 7. 日志与隐私

- `logs/events_*.jsonl`：create/start、create/commit、create/cancel、edit/start、edit/commit、edit/end、
  pluck（含频率/速度/力度/交点）、tracking/lost、tracking/recovered、identity/uncertain、audio/*、session/end。
- `logs/metrics_*.json`：单次会话的 FPS、推理延迟、事件计数、音频模式与延迟代理指标。
- `logs/snapshot_*.png`：退出时的一帧画面（便于事后核对渲染结果）。
- **不保存摄像头录像、不上传任何数据。**

## 8. 故障排查

| 现象 | 处理 |
|---|---|
| `startup failed: camera index 0 could not be opened` | 系统设置 → 隐私与安全性 → 摄像头，给终端/IDE 授权后重启终端 |
| HUD 显示 `audio SILENT` | 输出设备打不开（该模式会在 events 里记 `audio/unavailable`，**不算音频验证通过**）；检查 `sd.query_devices()`，或用 `audio.device` 指定设备号 |
| 帧率偏低 | 先看 HUD 的 `infer` 与 `frame` 两个数：推理 ~20 ms、相机读取 ~8 ms、渲染 ~4 ms；瓶颈在推理，`scripts/profile_loop.py` 可复现 |
| 双手捏合却没创建 | 端点捕获优先：先看 HUD 的 `state` 是否为 EDITING；创建后必须两只手都松开过才会重新武装。捏合有 ~5 帧（约 170 ms）滤波延迟，属抗抖动代价 |
| 光晕还是不够亮 | 先按 `G` 切强档；再确认 `vibration.glow_*` 未被改动。历史上"完全没有光晕"是 `_mark_dirty` 用了错坐标域导致合成从未执行（已在 R04 修复） |
| 觉得"没捏住就判成捏住"或反之 | 按 `D` 打开调试层：拇指-食指之间是捏合标尺线，颜色即状态（灰=OPEN、蓝/琥珀=CLOSING/OPENING、绿=PINCHED、红=INVALID），旁边有原始/滤波比值与证据数（如 `4/5`）。跑 `scripts/calibrate_pinch.py` 用你的手重新量；若 3D 空间更好可用 `--space world3d` 对比 |
| 看不到手指关键点 | 21 个关节点默认全部显示，指尖（4/8/12/16/20）更大；按 H 可切换到完整骨架 |
| 全屏没生效 | macOS 上 `WINDOW_FULLSCREEN` 会切独立 Space，再按 F 可切回 |
