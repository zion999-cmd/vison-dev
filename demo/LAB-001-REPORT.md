# LAB-001 Virtual Strings — 实验报告

**任务书**: [LAB-001.md](LAB-001.md)（Status: Proposed，2026-12-02）
**实现目录**: `/Users/bx/Workspace/vision-dev/demo/lab001-virtual-strings/`
**报告日期**: 2026-12-02（R02 修订见 §12；R04 修订见 §13，R04 覆盖 R03）
**结论**: 交互闭环、自动化测试、模型真实性核查、性能与音频链路均已完成实测；
**真人双手交互验收未执行（NOT RUN）**——本会话无法让真人按提示做握捏/拨弦动作，
因此 `10.2` 全部条目标记为 NOT RUN，不以单元测试或旁观者的偶发检测冒充通过。

---

## 0. 结论速览

| 项目 | 结果 | 证据 |
|---|---|---|
| 环境与依赖 | ✅ 可用（Python 3.12.11 / mediapipe 0.10.21 / Intel x86_64） | §1、§7 |
| 模型下载与校验 | ✅ 7,819,105 B，SHA-256 已记录 | §7 |
| 代码实现 | ✅ 交互闭环全部功能（创建/编辑/拨弦/振动/复音/撤销/清除/HUD） | §2 |
| 自动化测试 | ✅ **80 passed / 0 failed**（机器上有摄像头与声卡，测试本身不依赖它们） | §4 |
| 真实摄像头 + 真实模型 | ✅ 1280×720（30 fps 源）逐帧推理，多次运行 0 dropped，无崩溃 | §6 |
| 真实音频设备 | ✅ 48 kHz，xruns 0，峰值 0.478，无削波 | §6.4 |
| 左右手语义 | ✅ 用两张真实手部照片核查了"镜像一次后直接信任 label"的策略 | §7.3 |
| 真实模型驱动的端到端拨弦 | ✅ 把真实手部照片回放成运动序列，模型输出经速度→穿越→力度→合成器产生 160 Hz 拨弦 | §7.4 |
| 性能目标（≥25 FPS 追踪） | ⚠️ 无窗口空闲 28.1 FPS（达标）／有负载 21–26（未达标）／带窗口全屏 14–15（未达标）；瓶颈已定位 | §6.2 |
| 感知→声音延迟（代理指标） | ⚠️ 典型 57–65 ms，p95 约 92 ms（代理，非声学实测） | §6.5 |
| 真人双手交互验收 | ❌ **NOT RUN**（见 §5） | §5 |
| 10 分钟连续运行 | ✅ 自动化 soak 通过：12763 帧、0 dropped、0 xrun、推理 p95 21.8 ms 无漂移；但**无真人参与** | §6.6 |
| 不修改 visionDev 主线 | ✅ `git status` 仅 `?? demo/`，未提交、未推送 | §10 |

---

## 1. 实际目录与环境

```text
/Users/bx/Workspace/vision-dev/demo/
├── LAB-001.md                     # 任务书（未改动）
├── LAB-001-REPORT.md              # 本报告
└── lab001-virtual-strings/        # 实现（独立目录，未纳入 visionDev 主线）
    ├── config.yaml  main.py  requirements.txt  README.md
    ├── src/        # camera / hand_tracker / hand_motion / gesture / string_engine
    │               # collision / vibration / audio / renderer / telemetry / config
    ├── tests/      # 80 个测试
    ├── scripts/    # fetch_model / verify_audio / verify_model_image
    │               # verify_model_replay / profile_loop
    ├── models/     # hand_landmarker.task（不进版本控制）
    ├── assets/     # 两张公开手部照片，仅用于模型核查
    └── logs/       # events_*.jsonl / metrics_*.json / snapshot_*.png
```

任务书建议的 `vision-labs/lab001-virtual-strings/` 结构被放到 `demo/` 下，因为任务书与要求的
报告路径都在 `demo/`，且 `demo/` 在 visionDev 仓库中处于未跟踪状态，物理上无法污染主线。

**实测环境**

| 项 | 值 |
|---|---|
| 主机 / OS | MacBook Pro（Intel i9，Darwin x86_64）/ macOS 14.7.6 (23H626) |
| Python | 3.12.11（conda env `vision-lab001`） |
| mediapipe | 0.10.21（`macosx_11_0_x86_64` wheel，CPU delegate，XNNPACK） |
| numpy / opencv / sounddevice / PyYAML / pytest | 1.26.4 / opencv-contrib-python 4.11.0.86 / 0.5.5 / 6.0.3 / 8.4.2 |
| 摄像头 | 内置，`cv2.VideoCapture(0, CAP_AVFOUNDATION)` → 1280×720 |
| 音频输出 | 系统默认 `MacBook Pro扬声器`（Core Audio，2ch） |

**为什么没有直接用 `vision-dev` 环境**（这是唯一的环境偏离，理由有实测支撑）：

```text
$ conda activate vision-dev && pip install --dry-run mediapipe==0.10.21
ERROR: Could not find a version that satisfies the requirement mediapipe==0.10.21 (from versions: none)
$ conda activate vision-dev && pip install --dry-run mediapipe
ERROR: ... (from versions: none)
```

- `vision-dev` 是 **Python 3.13.5**；mediapipe **0.10.21 是最后一个提供 macOS x86_64 wheel 的版本**，
  只有 cp39–cp312；cp313 无 wheel。
- mediapipe 0.10.30 / 1.x 的 macOS wheel **只有 arm64**，本机是 Intel x86_64，装了也没有二进制。
- 而且 0.10.21 要求 `numpy<2`、`protobuf<5`，`vision-dev` 是 numpy 2.4.6 / protobuf 7.35.0，
  装进去必须把主环境降级 —— 会破坏 visionDev 主线，违反任务书 `NOT Included`。

因此使用同一套 conda 下的独立环境 `vision-lab001`（Python 3.12.11），
**`vision-dev` 一个包都没有被增删改**。

---

## 2. 实现功能

| 任务书条目 | 实现 | 关键位置 |
|---|---|---|
| 4.1 全屏镜像 / 统一坐标 | 相机帧 → 居中裁剪(cover) → 镜像 → 该画布同时用于显示与推理；世界坐标 = 像素/屏宽（y 预乘宽高比），窗口尺寸变化按归一化位置重映射 | `src/camera.py`、`StringEngine.remap_aspect` |
| 4.2 双手创建 | 双手捏合进入 CREATING，两端点=两指中点，颜色只随机一次；任一手有效松开即提交；< 最小长度取消；提交后必须重新武装 | `src/string_engine.py` |
| 4.3 单手编辑 | 捏合事件在 `capture_radius` 内捕获最近空闲端点；只移动该端点；不越过最小长度；同端点不可两手占用；一次只编辑一条弦的一个端点；编辑中的弦不响应拨弦 | 同上 |
| 4.4 拨弦 | 上帧→本帧食指线段与静止弦线段真穿越（`0<t≤1` 且 `0≤u≤1`）；力度=法向速度映射；每（手,弦）独立防抖+重新武装；一帧多弦按交点顺序全部触发；双手可复音；丢失/身份不确定/状态切换/长帧间隔一律不连线 | `src/collision.py`、`StringEngine._detect_plucks` |
| 4.5 音高/音色/力度 | `f = clamp(80/L, 80, 1200)`；Karplus-Strong；力度→音量与初始振幅；有界 24 voices（抢占计数）；`tanh` 软限幅防削波；设备不可用进入显式 SILENT | `src/audio.py` |
| 4.6 视觉振动 | `A·e^{-d·t}·sin(πu)·cos(ωt)`，两端恒 0；视觉频率 2.5–8 Hz 与音频解耦；碰撞只用静止基准线段 | `src/vibration.py` |
| 5 手势状态与可靠性 | 每手 FREE/PINCHED/EDITING/LOST；捏合迟滞+2 帧去抖+掌尺度门槛；handedness 标签+位置连续性校验；label 交换与双手贴近判为不确定；丢失≠release；恢复已张开则静默取消（不发假 release） | `src/hand_motion.py`、`src/gesture.py` |
| 7 调试与遥测 | HUD：相机/追踪 FPS、推理延迟、左右手状态、捏合比值、食指速度、交互状态、弦数、拨弦数、voice 数、丢失计数；JSONL 事件（create/edit/pluck/tracking/audio/overload） | `src/renderer.py`、`src/telemetry.py` |
| 8 快捷键 | F / D / H / C / Z / M / ESC 全部实现并经测试 | `main.py::_handle_key` |

---

## 3. 启动方式

```bash
conda activate vision-lab001
cd /Users/bx/Workspace/vision-dev/demo/lab001-virtual-strings
python scripts/fetch_model.py     # 首次：下载模型并校验 SHA-256
python main.py                    # 全屏演示（ESC 退出）
```

其它入口：`--no-window --seconds N`（无窗口计时）、`--no-audio`、`--json-out`、
`--stress-audio HZ`（诊断用合成拨弦）；`python -m pytest tests -q`；详见 `README.md`。

---

## 4. 测试证据（自动化，无需摄像头/声卡）

```text
$ conda activate vision-lab001 && cd demo/lab001-virtual-strings
$ python -m pytest tests -q
........................................................................ [ 90%]
........                                                                 [100%]
80 passed in 1.79s
```

80 项 = 创建 7 + 编辑 9 + 拨弦 17 + 运动/可靠性 10 + 音频 12 + 振动与音高 9 +
状态操作 6 + 渲染/配置 7 + 主循环集成 3。

对应任务书 `10.1` 逐条：

| 10.1 要求 | 测试 | 结果 |
|---|---|---|
| 双手捏合、任一手主动释放只提交一条弦；持续捏住不重复创建 | `test_create.py::test_two_hand_pinch_starts_creation`、`::test_release_by_either_hand_commits_exactly_one_string`、`::test_release_uses_last_valid_pinch_position` | PASS |
| 最小长度、任意角度、随机颜色保持、端点最近选择、占用冲突 | `test_create.py::test_too_short_string_is_cancelled`/`::test_arbitrary_angle_and_length`/`::test_color_is_chosen_once_and_kept`；`test_edit.py::test_capture_priority_is_by_distance_then_handedness`/`::test_second_hand_cannot_take_the_same_endpoint` | PASS |
| 单手编辑只移动目标端点、另一端固定、频率更新 | `test_edit.py::test_capture_nearest_endpoint_and_move_only_that_end`/`::test_edit_updates_frequency`/`::test_edit_cannot_go_below_min_length_and_keeps_last_valid` | PASS |
| 水平/垂直/斜弦命中；平行、延长线、静止不误触 | `test_pluck.py` 8 项（`test_horizontal_…`/`vertical`/`diagonal`/`parallel_motion`/`extension_line`/`stopping_short`/`static_fingertip`/`below_min_normal_speed`） | PASS |
| 快速跨帧扫弦命中全部交点；双手独立复音 | `test_pluck.py::test_fast_sweep_hits_every_string_in_trajectory_order`/`::test_two_hands_pluck_polyphonically_in_one_frame` | PASS |
| 捏合迟滞、拨弦防抖与重新武装、慢/快法向速度映射 | `test_motion.py::test_pinch_hysteresis`/`::test_pinch_judgement_pauses_on_invalid_palm_scale`；`test_pluck.py::test_debounce_and_rearm`/`::test_rearm_requires_both_time_and_distance`/`::test_slow_and_fast_plucks_map_to_different_force` | PASS |
| 长短弦频率单调、限幅、同一尺度下比例变化音高一致 | `test_vibration_pitch.py::test_frequency_decreases_with_length`/`::test_frequency_clamps`/`::test_frequency_uses_one_shared_scale_not_per_axis_normalisation`/`::test_remap_aspect_keeps_relative_screen_position` | PASS |
| 丢失/恢复/身份交换或不确定/过长帧间隔不产生假释放或假拨弦 | `test_motion.py::test_lost_hand_cancels_pending_creation`/`::test_recovery_with_open_hand_cancels_without_fake_release`/`::test_no_cross_loss_pluck_segment`/`::test_identity_swap_pauses_interaction`/`::test_close_hands_are_identity_ambiguous`/`::test_lost_is_not_a_release`/`::test_samples_since_transition_blocks_immediate_pluck`；`test_pluck.py::test_long_frame_gap_does_not_pluck` | PASS |
| 振动端点固定/振幅衰减；音频样本有限、混音不削波 | `test_vibration_pitch.py::test_endpoints_never_move`/`::test_amplitude_decays_and_dies`/`::test_reexcitation_never_shrinks_an_active_string`/`::test_visual_frequency_is_decoupled_and_bounded`；`test_audio.py::test_voice_is_bounded_and_does_not_grow`/`::test_max_voices_bounds_polyphony`/`::test_mix_never_clips`/`::test_pluck_does_not_block_and_decays`/`::test_pitch_follows_requested_frequency` | PASS |
| C/Z 不留失效占用或交互状态 | `test_state_ops.py` 6 项；`test_app_integration.py::test_key_handlers_clear_and_undo` | PASS |
| （实现自检）向量化音频渲染与标量参考实现逐样本一致 | `test_audio.py::test_vectorised_render_matches_scalar_reference` | PASS |

补充：`test_app_integration.py` 用桩相机/桩追踪驱动**真实的**主循环，
证明"指尖穿越 → StringEngine → SynthEngine → JSONL 事件 → metrics.json/截图"整链路可跑通
（`test_loop_turns_a_crossing_into_pluck_audio_and_event`），并证明无音频设备时
`audio_mode == "silent"`、`audio_error` 被显式记录、峰值 0 —— 静音不会被当成通过。

---

## 5. 真人本地验收（`10.2`）

**全部 NOT RUN。** 原因：本会话是无人值守的自动化执行，没有让真人站到摄像头前按提示完成
握捏/拖动/拨弦动作的机会，也不能把"合成关键点轨迹测试通过"或"偶发检测到手"当成真人验收。

| 10.2 条目 | 结果 | 说明 |
|---|---|---|
| 启动正常、画面全屏镜像、关键点叠加位置一致 | **部分 PASS / 观感 NOT RUN**：`python main.py --seconds 8`（全屏）与 10 s（窗口/全屏各一次）都正常开窗、运行、退出并写出 metrics 与截图；镜像与坐标变换有测试与截图证据。"人眼看到的是否对齐/好看"未由人确认 | `logs/snapshot_20261202_210556.png`、§6.1 E/F |
| 同时追踪双手各 21 关键点、左右手对应正确 | **NOT RUN**（模型侧有实物照片证据：§7.3；双手同时在画面中未验） | — |
| 双手捏合拉伸释放创建；连续创建 ≥10 条任意角度 | **NOT RUN**（引擎可创建 12 条任意角度的证据：`test_create.py::test_many_strings_are_allowed`） | — |
| 单手调端点 + 另一手拨其他弦 | **NOT RUN**（`test_edit.py::test_edited_string_does_not_pluck` 覆盖规则，非真人） | — |
| 长弦低音/短弦高音；慢拨轻/快拨重；振动与声音同步衰减 | **NOT RUN**（映射与衰减有单元测试；"听起来如何"未由人确认） | — |
| 快速扫多弦连续发声；双手同时拨弦复音 | **NOT RUN**（复音事件层面 PASS，听觉未验） | — |
| 遮挡/离开/重入/双手交叉不产生假弦假拨；记录误检漏检 | **NOT RUN**（规则层面由 7 个测试覆盖；真实遮挡下的误检率未测量） | — |
| 连续 10 分钟无崩溃、无持续音频卡顿、正常退出释放设备 | **部分自动化**：10 分钟 soak 见 §6.6（无摄像头前人手参与）；"释放设备"由 `camera.released`/`stream.close()` 与进程退出验证 | — |
| 记录实际 FPS、推理延迟、丢失与音频延迟 | **已实测**（§6），但不是"真人交互中"的数字，仅空场景数字 | 见 §6.2 |

未验证项对结论的影响：交互**逻辑**正确性有 80 个自动化测试与真实模型/真实音频链路支撑，
但"真人手在真实光照与运动下是否顺畅、误触率多少"**没有数据**，不能宣称可用。

> 需要时可用一条命令补做：`python main.py` 后按 README 的手势操作，事件日志会自动记录
> create/commit、edit、pluck（含频率/速度/力度/交点），据此逐项打分。

---

## 6. 性能实测

测量方法：`python main.py --no-window --seconds N --json-out …`（真实摄像头 + 真实模型 +
真实渲染，无 GUI 事件循环），加 `scripts/profile_loop.py` 逐阶段打点，
`ps -o %cpu` 采样进程 CPU。**注意**：同一台机器在测量期间也跑着执行本任务的进程，
数据有噪声，因此给出多次运行的区间而不是单点。

### 6.1 数据

| 运行 | 时长 | 稳态 FPS | 平均 FPS | 帧时间 mean/p95 | 推理 mean/p95 |
|---|---|---|---|---|---|
| A | 20 s（音频开） | 25.99 | 24.09 | 33.34 / 37.58 ms | 21.03 / 23.59 ms |
| B | 20 s（音频关） | 22.51 | 20.92 | 53.42 / 75.26 ms | 26.68 / 39.03 ms |
| C | 30 s（音频开） | 23.51 | 21.81 | 41.43 / 68.71 ms | 23.90 / 38.60 ms |
| D | 20 s（音频开，首次） | — | 21.59 | 34.48 / 39.37 ms | 21.04 / 23.94 ms |
| G | 20 s（音频开，**机器空闲**，最终代码） | **28.07** | 25.99 | 34.48 / 39.87 ms | 21.50 / 24.55 ms |
| E | 10 s **全屏窗口** | 13.99 | 11.73 | 64.61 / — ms | 46.92 / 44.80 ms |
| F | 10 s **普通窗口** | 14.55 | 12.41 | 47.31 / 52.21 ms | 29.04 / 33.16 ms |

`fps_steady` 是跳过前 10 帧（模型构建 + 首帧）后的稳定段帧率。
音频开/关的差异落在噪声范围内（B 反而更慢），说明音频回调不是瓶颈。

复现方法：`python main.py --no-window --seconds 20 --json-out logs/perf.json`。
A–F 是在本报告写作过程中（同机还有其他命令在跑）测的，G 是全部完成后机器空闲时测的。
两次同为"音频开、无窗口、20 s、最终代码"的 G 与 A 相差 2 FPS，说明**同机负载的影响约 ±10%**。

**带窗口运行明显更慢（14–15 FPS，而 `--no-window` 是 22–26 FPS）**：
`imshow` + `waitKey` + WindowServer 合成本身每帧要 10–15 ms，并且会拉高推理耗时
（29–47 ms vs 21 ms，见 E/F 与 A–D 的 `infer` 对比）。`display/resize` 事件为空，
说明画布一直是 1280×720，慢的不是我的 resize 而是显示路径本身（Retina 上屏放大 + 合成）。
这是**演示可用性**的主要瓶颈，不是渲染代码的问题。

### 6.2 逐阶段分解（`scripts/profile_loop.py 150`）

```text
frames=155  wall=7.66s  loop_fps=20.2   (含约 2.5 s 模型冷启动)
read        mean   7.71 ms   p50   7.91   p95   9.91     # cv2 VideoCapture（阻塞）
transform   mean   0.60 ms   p50   0.57   p95   0.66     # 裁剪+镜像+缩放
infer       mean  20.52 ms   p50  20.19   p95  22.58     # Hand Landmarker
track       mean   0.05 ms   p50   0.05   p95   0.05     # 身份/手势/引擎全部逻辑
render      mean   4.44 ms   p50   4.46   p95   4.64
```

稳态帧时间 ≈ 7.7 + 0.6 + 20.5 + 0.05 + 4.4 ≈ **33 ms → ~30 FPS** 是当前实现的物理上限；
实际应用内测得 22.5–26 FPS，差额来自音频线程、事件日志与系统负载波动。

**瓶颈**：`infer`（21 ms，占 60%）> `read`（7.7 ms）> `render`（4.4 ms）。
试过缩小推理输入：1280×720 → 960×540 → 640×360 反而更慢（28–29 ms，非单调），
所以**没有**为此引入第二套坐标/缩放逻辑（不做过度的模型调优）。

**结论：`≥25 FPS 追踪` 是探索性目标。**
机器空闲时的无窗口运行（G，最终代码）达到 **28.07 FPS 稳态 / 25.99 FPS 平均**，达标；
同一台机器上并行有其他任务时（A–D、soak 前段）降到 21–26 FPS，勉强/未达标；
**带窗口或全屏时只有 14.0–14.6 FPS，明显未达标**。也就是说这个目标对"机器状态"和
"是否上屏"非常敏感，不能给一个单一数字了事。
影响：拨弦判定用真实帧间时间，功能正确；但快速扫弦时可采样到的交点变少，
视觉振动更易出现步进感。若要达标，需换更快的感知后端或降分辨率/降频（会牺牲精度），
本实验按要求先记录瓶颈、交付可用结果。

### 6.3 CPU 占用

`ps -o %cpu` 采样 5 次：**69.1 / 75.5 / 74.0 / 78.7 / 74.2 %**（单进程，约占 0.75 个核），
RSS 稳定在 362–380 MB（10 分钟 soak 后见 §6.6）。

### 6.4 音频链路（真实设备）

```text
$ python scripts/verify_audio.py          # 空载
audio mode: device   error: None
sample rate 48000  blocksize 512  device latency 21.1 ms
callbacks 159  xruns 0  peak 0.4783  active 6
pluck->first-render proxy: p50 2.89 ms  p95 5.57 ms (n=6)
RESULT: OK

$ python scripts/verify_audio.py          # 与 10 分钟 soak 并行（有负载）
callbacks 210  xruns 0  peak 0.4446  active 6
pluck->first-render proxy: p50 6.2 ms  p95 9.0 ms (n=6)
RESULT: OK
```

**实测发现并修复的过载风险**：最初 `render()` 用逐样本 Python 循环实现 Karplus-Strong，
24 个并发 voice × 512 帧 = 57.8 ms/回调，而回调预算是 10.67 ms（512/48000）—— 一旦复音数上去
必然连续 xrun。改为"每个周期一次性向量化更新延迟线"（数学上与标量实现逐样本等价，
由 `test_vectorised_render_matches_scalar_reference` 保证），实测：

| 并发 voice | `render(512)` 均值 | p95 | 占回调预算 |
|---|---|---|---|
| 1 | 0.083 ms | 0.126 ms | 0.8 % |
| 6 | 0.542 ms | 0.640 ms | 5 % |
| 24 | 5.074 ms | 5.690 ms | 48 % |
| 24（修复前逐样本标量实现） | 57.76 ms | 60.81 ms | 542 %（必然 xrun） |

- Karplus-Strong 在回调线程渲染，拨弦只入队、不同步播放整段声音，视觉循环不被阻塞。
- 6 个并发 voice 峰值 0.4783（`tanh` 软限幅保证 <1.0，测试 `test_mix_never_clips`）。
- 设备打不开时进入显式 `SILENT` 模式并记 `audio/unavailable`，**不算音频验证通过**
  （`test_audio_output_falls_back_to_silent_on_bad_device`、`test_loop_reports_silent_audio_and_never_claims_success`）。

### 6.5 感知→声音延迟（**代理指标**）

只能量到"音频回调送出第一个样本"，**不是扬声器实际出声**，因此明确标为代理：

| 组成 | 数值 |
|---|---|
| 感知（一帧最迟） | 帧时间 mean 33–41 ms（p95 最多 75 ms） |
| 引擎+入队 | 0.05 ms（`track` 阶段整体开销） |
| 拨弦→首样本渲染 | p50 2.89 ms / p95 5.57 ms（空载实测）；10 分钟 soak 中有负载时为 p50 4.45 / p95 9.08 ms |
| 后端上报输出延迟 | 21.1 ms（`stream.latency`） |
| **合计（典型 / p95 帧）** | **≈ 57–65 ms / ≈ 92 ms** |

对照 `10.2` 建议的 ≤100 ms：典型帧时间下满足，p95 帧不保证。
其中感知占 60%，所以真正的改进点是推理，而不是音频。

### 6.6 稳定性与 soak

- 20/30 秒运行多次：`dropped_frames = 0`，无异常退出。
- 运行截图：`logs/snapshot_20261202_205701.png`（1280×720，含 HUD，镜像方向正确、
  HUD 文字未被镜像），日志 `logs/events_*.jsonl`、`logs/metrics_*.json`。
- 其中一次 20 秒运行里，摄像头拍到有人从画面左侧走过，模型短暂检测到 1 只手
  （`tracking/first` / 复现性一般），**这不是真人交互验收**，只说明"真帧 + 真模型"通路是活的。
- 带窗口/全屏的 8–10 s 运行：窗口能开、能全屏、能退出，`dropped_frames = 0`，
  metrics 与截图正常落盘；但帧率降到 14–15 FPS（§6.1 E/F）。**"全屏观感/对齐"仍需人确认。**
- 10 分钟连续运行 soak（`--stress-audio 2`，每 0.5 s 一次合成拨弦以持续压测音频）：
  结果见下节。

**10 分钟 soak 结果**（`--no-window --seconds 600 --stress-audio 2`，真实摄像头 + 真实模型 +
真实声卡，每 0.5 s 一次合成拨弦）：

```text
duration_s          600.01
frames              12763        dropped_frames 0
fps_avg             21.27        fps_steady 21.32（全程）/ 29.73（末尾 120 帧窗口）
infer_ms            mean 20.80   p95 21.83      ← 10 分钟无退化，无热降频
frame_ms            mean 33.87   p95 35.68
audio_mode          device       xruns 0        peak 0.3512   voice_steals 0
synth_latency_proxy p50 4.45 ms  p95 9.08 ms  (n=256)
device_latency_ms   21.08
tracking            lost 52 / recovered 50 / identity 1 / low-score rejected 8
stress/pluck 事件   1135 条（2 Hz × 600 s ≈ 1200，差值为队列 flush 时机）
```

结论：**10 分钟连续运行无崩溃、无 xrun、推理延迟无漂移、退出后设备释放**；
`lost/recovered` 计数来自摄像头前真实经过的人和物（空场景下模型偶有检测），
也说明"丢失不产生假 release/假拨弦"这条规则在真实噪声下没有误触发建弦事件
（`create/*` 全程为 0）。但 soak **没有真人参与**，因此不构成 `10.2` 的通过证据。

---

## 7. 模型与依赖核查

### 7.1 模型

| 项 | 值 |
|---|---|
| URL | `https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task` |
| 大小 | 7,819,105 bytes |
| SHA-256 | `fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1` |
| 运行模式 | `RunningMode.VIDEO`，`num_hands=2`，CPU delegate，毫秒时间戳**严格递增** |

`scripts/fetch_model.py` 会重下并校验上述 SHA-256。

### 7.2 依赖锁定

`requirements.txt` 固定 `mediapipe==0.10.21`、`numpy==1.26.4`、`opencv-contrib-python==4.11.0.86`、
`sounddevice==0.5.5`、`PyYAML==6.0.3`、`pytest==8.4.2`（均为本机实测通过组合）。

### 7.3 左右手语义（用真实照片核查）

`python scripts/verify_model_image.py`（两张 Wikimedia 公开照片，见 `assets/`）：

```text
right_hand_palm  as-is: hands=1 label=Right score=0.97 landmarks=21 palm=0.272 pinch=0.79
right_hand_palm  mirrored: hands=1 label=Left  score=0.95
left_hand_open   as-is: hands=1 label=Left  score=0.88 landmarks=21 palm=0.343 pinch=1.39
left_hand_open   mirrored: 低于 0.65 置信度门槛，被丢弃（记录为无手）
RESULT: OK (model assumes selfie input; mirror-once policy is correct)
```

判定依据：两张照片都是自拍（前置摄像头）风格、pixel 已被镜像
（`Right Hand Palm.png` 掌心朝观察者、拇指在画面右侧，是"左手掌"的样子；`Open Palm of the Left
Hand` 拇指在画面左侧）。MediaPipe 文档声明 handedness 以这种自拍/镜像输入为前提，因此

- 原样输入（=镜像图）→ label 等于文件名所述的真实手 → 实测 `Right` / `Left` ✅
- 再镜像一次（=真实解剖）→ label 应为相反手 → 实测 `Left`（另一张因置信度不足被丢弃）

结论：**相机帧镜像一次后直接信任 label，不需要在代码里翻转左右**，与实现一致。
这也顺带验证了两件配置：张开手的捏合比值为 0.79/1.39，远高于 `pinch_exit=0.62`（不会误判捏合）；
而那张 0.58 分的低置信度图给出了 0.35 的幻影捏合比值 —— 这正是新增
`tracker.min_detection_score = 0.65` 的原因（低分观测直接丢弃，不进入交互）。

### 7.35 真人试用反馈与据此的修正（2026-12-02 晚）

首次真人试用（用户本人，非受控验收）提出三个问题，都已定位并修掉：

| 反馈 | 真实原因 | 修正 |
|---|---|---|
| 除食指外其他手指没有任何标记 | 渲染只画了食指尖（8）与捏合中心，`H` 关掉时 21 个关节点全部不可见 | 21 个关节点默认全部绘制（指尖 4/8/12/16/20 更大，掌根更大），`H` 只控制连接线 |
| 拇指-食指"捏线"看不出来 | 原来没有画这两点之间的连线，只有一个中点十字 | 画**捏合标尺线**：灰=张开 / 琥珀=迟滞带内 / 绿=已判捏合，并在线中点显示当前比值 |
| 手指还没捏在一起就判成捏住 | ① `pinch_enter=0.40` 过松（等于两指尖相距手掌长度 40%）；② **原始比值帧间抖动极大**，实测同一只手在 1.00 ↔ 0.15 之间跳，而手掌尺度只有 0.028–0.049（约 40–60 px），指尖 5 px 抖动即带来 ~0.12 的比值噪声 | ① 收紧到 `enter=0.18 / exit=0.32`（真人标定实测：真正相触时比值下限 0.136，张开手 ≥0.599）；② 阈值判定改用 5 帧窗口的 **p75**（要求 ≥4/5 帧低于阈值）进入、最近 3 帧中位数退出；③ 端点拖动改用**原始**比值判定置信度，避免中位数滞后导致松手瞬间端点跳动 |

标定数据（`scripts/calibrate_pinch.py`，真人 34 秒，60 条样本，`logs/pinch_calib_*.jsonl`）：

```text
pinch phase  n=29  min 0.136  p05 0.136  p10 0.136  p20 0.154  p50 0.256  p90 1.030  max 1.547
open  phase  n= 6  min 0.599  p05 0.674  p10 0.749  p50 1.030  p90 2.057
→ 相触 ≈0.14，张开 ≥0.60，阈值取 0.18 / 0.32 落在两者之间且远离噪声带
```

同时发现并修掉一个连带回归：中位数滤波会延迟"松手"的识别，若端点仍用中位数判断"仍在捏合"，
松手瞬间端点会跟着张开的手指中点漂移（实测偏移 0.05 world unit）。改为用原始比值判定后消失。

新增回归测试 3 条：交替抖动（0.9/0.05 交替）不得判为捏合、5 帧里只有 2 帧偏低不得判为捏合、
真实捏合必须在 7 帧内识别。另加 1 条 `world3d` 空间测试：二维透视压缩造成的假捏合在三维空间中消失。

### 7.4 真实模型驱动的端到端拨弦（回放照片，不是真人）

`python scripts/verify_model_replay.py [--mirror]`：把真实手部照片合成到画布上按每帧 18 px 向下扫，
**真实** 走一遍 `HandTracker → HandMotionTracker → StringEngine → SynthEngine`，
琴弦预置在 world y=0.28、长 0.5（应得 160 Hz）。

```text
$ python scripts/verify_model_replay.py
seeded string: 0.25..0.75 at y=0.28  (f = 160.0 Hz)
  PLUCK frame=19 hand=R f=  160.0 Hz speed= 0.42 u/s force=0.07 u=0.53 point=(0.517,0.280) voice=yes
frames=35 frames_with_hand=33 (94%) plucks=1 voices_created=1
RESULT: OK (real model drove a real pluck)

$ python scripts/verify_model_replay.py --mirror
  PLUCK frame=19 hand=L f=  160.0 Hz speed= 0.45 u/s force=0.08 u=0.47 point=(0.484,0.280) voice=yes
frames=35 frames_with_hand=35 (100%) plucks=1 voices_created=1
RESULT: OK (real model drove a real pluck)
```

这一条同时验证了三件事：模型输出确实能驱动拨弦；`f = k/L` 的绝对音高正确（0.5 长 → 160 Hz）；
镜像前后交点 `u` 从 0.53 变 0.47（对称），说明只镜像一次、没有重复镜像。
标注帧见 `logs/replay_018.png`。

**同时暴露的真实问题**：在早期更长/更靠下的扫动参数下，同一个手的 handedness 标签曾在跟踪中途
从 `Right` 翻成 `Left`（分数从 0.97 掉到 0.68）—— 这正是 §5 中"身份不确定即暂停"的存在理由：
翻转帧被判为 identity 变化，历史被清空、暂停 2 帧后才允许再交互。真人测试时必须重点观察这一点。

该脚本**不是**真人验证：手是静止图片在平移，没有真实捏合、没有遮挡、没有运动模糊。

---

## 8. 已知局限（误触/漏触/遮挡）

1. **无真人数据**：误检率/漏检率没有任何真实测量（§5），以下均为设计层面的已知风险。
2. **捏合比值的稳定性**：`dist(4,8)/dist(0,9)` 在手掌被部分遮挡、手掌尺度退化、
   或手背/掌心朝向剧烈变化时会有较大波动；用 `min_detection_score` 与 `palm_scale_min`
   两个门槛兜底，但仍可能在边缘姿态下漏判捏合。
3. **左右手标签的可靠性**：MediaPipe handedness 是分类结果而非测量，双手交叉、手掌朝下、
   背对手掌时可能翻转。本实现用位置连续性 + 双手贴近判"不确定"来止损，但这意味着
   **双手靠近到 3% 画面宽度以内时交互会被暂停**（宁可漏，不可错）。
4. **端点在释放瞬间的位置**：用"最后一次可信捏合位置"（`pinch_confident`）提交，
   因此手指张开过程中端点不会跟着跑；代价是捏合点与真实端点有 ≤ 半个手掌尺度的偏差。
5. **遮挡**：遮挡期间端点保留最后几何位置，超过 `grace_s=0.6 s` 才取消/释放；
   因此在遮挡 < 0.6 s 时，屏幕上会出现"不动的弦"（正确但没有反馈）。
6. **快速扫弦的采样**：一帧一次的轨迹采样意味着极快的甩动可能跨过整条弦而没有
   "交点位于有效弦段内"的证据（本实现要求 `0<t≤1`），属于宁可漏拨。
7. **音色**：Karplus-Strong 的整数延迟长度使高音区有 ±1.25% 的音高量化误差
   （1200 Hz 对应 40 样本）。够用，但不是乐器级。
8. **无 GUI 事件循环的测量**：`--no-window` 下没有 `imshow/waitKey` 开销，真实全屏运行
   的帧率可能略低（未单独测量，属 NOT RUN 的一部分）。

---

## 9. 遗留问题与建议

| 优先级 | 问题 | 建议 |
|---|---|---|
| 高 | 真人验收 10.2 全未执行 | 让真人按 README 操作 10 分钟，用事件日志逐项打分；这一步才能给出误触/漏触数据 |
| 高 | 无窗口 22.5–26 FPS、带窗口 14–15 FPS，未达到 ≥25 | 若要达标：先减显示路径（`imshow` 前把画布缩到 ~960×540 让合成器放大，或改用 GL 纹理上屏），再考虑每 2 帧推理 + 帧间插值；先量再说，不盲目调参 |
| 中 | 左右手标签翻转只有事后止损，无主动纠正 | 可用"手腕 x 与手掌朝向"做一致性投票，跨帧稳定后再放行交互 |
| 中 | 音高在 >1000 Hz 有量化误差 | 改用分数延迟（allpass）或加大采样率；非首版验收项 |
| 中 | 24 voice 时音频回调已占 48% 预算（5.07/10.67 ms） | 若要把 `max_voices` 提到 24 以上，需先做块级向量化之外的优化（例如整周期预渲染缓存）；当前 24 是实测安全的边界 |
| 中 | 端点捕获后弦会瞬时跳到捏合中心（最多 `capture_radius`） | 加一个 100 ms 的轴向吸附动画可改善观感，属体验优化 |
| 低 | `renderer` 每帧 4.4 ms，主要是发光粗线与 HUD 文字 | 若需要，可将 HUD 缓存为贴图、发光改为预烘焙 |
| 低 | 事件日志按帧 flush | 已是有界队列且空队列直接返回，长时间运行无膨胀 |

---

## 10. 与 `NOT Included` 边界核对

| 禁止项 | 状态 |
|---|---|
| 不修改 visionDev 主线代码/配置/依赖 | ✅ 未改；`git status` 仅 `?? demo/`，未提交、未推送 |
| 不引入 LLM / 多模态大模型 / 云端推理 / 训练 / 身份识别 | ✅ 全部本地 CPU：MediaPipe + numpy + OpenCV + Karplus-Strong |
| 不开发脸部/身体感知、不做 LAB-002/003 | ✅ 只用手部 21 关键点 |
| 不建公共 SDK / 插件框架 / 跨实验抽象 | ✅ 单目录、单入口；`src/` 仅按职责分文件 |
| 不做三维锚点 / SLAM / 深度 / 真实力学 | ✅ 二维固定屏幕坐标；力度是速度代理量 |
| 不做专业音色建模 / MIDI / 音序器 / 录音 / 复杂 GUI | ✅ 无素材、无 MIDI、无录音；GUI 只有 OpenCV 窗口 + 按键 |
| 不做 Web 服务 / 数据库 / 账户，不采购硬件 | ✅ 无 |
| 不无止境优化模型 | ✅ 只测了输入分辨率一项（无收益即停止），瓶颈已记录 |

`git` 记录：

| 项 | 值 |
|---|---|
| 远端 | `git@github.com:zion999-cmd/vison-dev.git` |
| 分支 | `lab/lab001-virtual-strings`（从当时的工作分支 `fix/frame-diff-and-dead-code` 拉出，不影响 `master`） |
| 提交 | `b62fa72` `feat(lab001): add Virtual Strings hand-perception lab` |
| 变更 | 33 个文件，+4830 行（全部在 `demo/` 下） |
| 未提交内容 | `models/hand_landmarker.task`、`logs/`、`assets/`、`.pytest_cache/`（由 `demo/lab001-virtual-strings/.gitignore` 排除；模型用 `scripts/fetch_model.py` 一键重取并校验 SHA-256） |
| visionDev 主线 | 未改动：该提交只新增 `demo/`，`git diff` 对已跟踪文件为空 |

单提交审阅地址：
`https://github.com/zion999-cmd/vison-dev/commit/b62fa722900921ed9fdd1a7635d668edbee780bc`
分支：
`https://github.com/zion999-cmd/vison-dev/tree/lab/lab001-virtual-strings`

---

**附：可复现的实验命令清单**

```bash
conda activate vision-lab001
cd /Users/bx/Workspace/vision-dev/demo/lab001-virtual-strings
python scripts/fetch_model.py          # 模型 + SHA-256
python -m pytest tests -q              # 80 passed
python scripts/verify_model_image.py   # 左右手语义 / 21 关键点 / 捏合比值
python scripts/verify_audio.py         # 真实声卡：xruns / peak / 延迟代理
python scripts/verify_model_replay.py  # 真实模型驱动端到端拨弦（回放照片）
python scripts/profile_loop.py 150     # 逐阶段耗时
python main.py --no-window --seconds 20 --json-out logs/perf.json
python main.py                         # 全屏交互（需真人）
```

---

# 12. R02 修订：捏合感知与视觉反馈

**任务书**: [LAB-001-R02.md](LAB-001-R02.md)　**基线**: `10c56f1`（R02 审阅版本）
**分支**: `lab/lab001-virtual-strings`　**报告日期**: 2026-12-02
**测试基线**: R02 前 86 passed → R02 后 **115 passed / 0 failed**

## 12.1 R01 遗留项逐条交代

| R01/R02 要求 | 状态 | 证据 |
|---|---|---|
| 独立 2D/3D 测量、单位、有效性、历史 | ✅ | `src/gesture.py::extract_features` 每帧同时算 `ratio_2d`/`palm_2d`（屏幕宽度单位，已做宽高比修正）与 `ratio_3d`/`palm_3d`（米），分别记录 |
| 3D 模式缺世界 landmark 时**不得**静默回退 2D | ✅ | `test_pinch_evidence.py::test_world3d_mode_does_not_fall_back_to_2d`（`reason="no_world"`，`ratio=None`） |
| 拒绝畸形/非有限几何、手掌尺度过小、过期数据 | ✅ | `test_nonfinite_geometry_is_rejected`、`test_palm_scale_gate_pauses_the_measurement`；`palm_scale_min`(2D) 与 `palm_scale_min_m`(3D) 分别按空间生效 |
| 区分"已确认捏合 / 本次测量有效 / 允许移动端点" | ✅ | `PinchMeasurement.confirmed` / `.valid`+`.reason` / `.confidence_ok`，`HandInput.gauge_state` 作为对外唯一标签；端点拖动只认 `pinch_confident`（=confirmed 且**原始**比值 ≤ exit） |
| 无效测量不得移动端点、建弦、触发 release、合成拨弦轨迹 | ✅ | `test_invalid_measurement_never_moves_an_endpoint`；engine 的 capture/create 都要求 `measurement_valid`；`PinchDetector` 在无效帧不追加证据、不产生事件 |
| 全窗口 warm-up；不连续时重置未完成证据 | ✅ | `warmup_samples=2`；`HandTrack.reset_motion()` 调用 `detector.reset()`（清证据窗，**保留** confirmed 以维持恢复语义）——`test_warmup_prevents_instant_pinch` |
| 证据计数语义写清（不再声称百分位等于固定样本数） | ✅ | 进入 = 最近 `enter_window=5` 个**原始**样本里 ≥`enter_evidence=4` 个 < `pinch_enter`；退出 = 最近 `exit_window=3` > `exit_evidence=2` 个 > `pinch_exit`。中位数仅用于显示，不参与判定（旧实现的中位数滞后问题因此消失） |
| 不跨手/跨无效间隙/跨测量空间合并样本 | ✅ | 每只手一个 `PinchDetector`；无效帧不追加；`flow` 只使用当前 `pinch_space` 的比值 |
| 修复"一帧捏合事件丢失"（过滤状态翻转但原始置信短暂失败） | ✅ | 有界 pending intent（`pending_timeout_s=0.6`，可被消费一次，release/lost>grace/identity 歧义即取消）：`test_pinch_event_is_not_lost_when_geometry_blinks`、`test_pending_intent_expires` |
| 创建与端点捕获都要求置信 | ✅ | `_can_create` 与捕获分支均检查 `measurement_valid && pinch_confident` |
| 持续捏住不重复创建；双手需重新武装 | ✅ | 既有 `_armed` 契约保留（`test_release_by_either_hand_commits_exactly_one_string`） |
| 恢复时已张开 ≠ 观测到的 release；恢复语义保留 | ✅ | `test_recovery_with_open_hand_cancels_without_fake_release`、`test_lost_is_not_a_release` |
| 恢复首帧延迟/无效样本、release+loss 同时发生的优先级 | ✅ | 新增 `test_simultaneous_release_and_loss_cancels_instead_of_committing`（loss 优先，取消而非提交） |
| 不跨越不连续合成运动线段 | ✅ | `test_no_cross_loss_pluck_segment`（恢复帧 `prev_index_tip=None`） |
| 区分 handedness 分类置信度与 landmark 精度 | ✅ | 配置项改名语义 `min_detection_score` 注释为 handedness 置信度；日志/HUD 字段为 `handedness_conf`，**不**当作逐点质量分使用 |

## 12.2 特征候选比较（不是只调阈值）

同一份输入、同一套生产逻辑，只切换特征。合成场景含 OPEN/PINCH/TRANSITION、**手指靠近但不接触**、
**食指指向镜头（2D 透视压缩）**、**2 帧快速扫过的瞬态**：

```
$ python scripts/replay_landmarks.py --synthetic                 # A: screen2d（当前生产配置）
$ python scripts/replay_landmarks.py --synthetic --space world3d  # B: world3d
$ # C = A + 离线速度门限（只删除确认，不新增）
```

| 候选 | 样本 | TP | FP | FN | TN | precision | recall | 确认延迟 |
|---|---|---|---|---|---|---|---|---|
| A `screen2d` | 194 | 43 | **27** | 2 | 97 | 0.614 | 0.956 | 100 / 33 ms |
| B `world3d` | 194 | 43 | **0** | 2 | 124 | **1.000** | 0.956 | 100 ms |
| C `screen2d`+速度门限 | 194 | 31 | 27 | 14 | 97 | 0.534 | 0.689 | — |

结论（**仅限合成数据**）：

* A 的 27 个假阳性全部来自"食指指向镜头"——2D 距离被透视压缩到 0.11，而 3D 比值仍是 0.62；
* B 在该场景没有假阳性，召回相同，**但这是我在合成数据里亲手构造的失效模式**，
  不能当作真实世界证据；`world3d` 仍是单目估计，不是接触测量；
* C 反而更差：2 帧瞬态本来就被 4/5 证据窗挡住（FP 一个没去掉），却削掉了 14 个真阳性 → **不采纳**。

真实数据的判定：**INCONCLUSIVE**（见 12.3）。因此 `pinch_space` 保持 `screen2d`，阈值保持临时值
（`0.18 / 0.32`），并在配置里注明"等标定数据"。

## 12.3 标定工具（已重写，等待真人）

`scripts/calibrate_pinch.py`：

* **全英文提示**（Hershey 字体不能渲染中文，旧版的中文提示是乱码）；
* 等到连续 3 帧看到手才开始计时（可无人启动），窗口内有倒计时；
* 分相标注：`OPEN_HOLD` / `PINCH_HOLD` / `TRANSITION` / `NEGATIVE_NEAR` / `NEGATIVE_POINT` /
  `NEGATIVE_SIDE` / `VALIDATION`；`VALIDATION` **不参与拟合**，只用于检查冻结后的阈值；
* 每帧记录：时间戳、标签、手别、handedness 置信度、valid+reason、2D/3D 比值与手掌尺度、
  拇指/食指关节角、闭合速度、证据数/窗口、相位、confirmed、event，以及 21 点 2D/3D landmark（供离线复现）；
* 输出：覆盖率、按原因统计的拒绝率、各相分位数与 MAD（相内抖动）、候选 A/B/C 在同一批有效样本上的
  TP/FP/FN/TN，以及 **SEPARABLE / INCONCLUSIVE** 判决（样本不足或分布重叠即 INCONCLUSIVE，
  不强推阈值）；
* 明确声明标签来源是"被提示的姿势"，不是被验证的物理接触。

**状态：NOT RUN**——需要真人。本会话没有在有人配合的情况下跑完整标定（前两次尝试弹出的窗口无人操作，
仅采到 60 条 `prepare` 相样本，已记录在 `logs/pinch_calib_*.jsonl`）。工具本身已通过语法、
日志与统计路径的人工检查，但**没有真实标定结论**。

## 12.4 Replay 路径

`scripts/replay_landmarks.py` 用时间戳 landmark 序列驱动**生产**的
`HandMotionTracker + StringEngine`（无摄像头、无音频）：

```
$ python scripts/verify_model_replay.py --record /tmp/lm.jsonl   # 真实模型 + 真实手部照片 → 记录
frames=35 frames_with_hand=33 (94%) plucks=1 ... RESULT: OK
$ python scripts/replay_landmarks.py --recording /tmp/lm.jsonl --seed-string 0.28
{samples: 33, valid: 33, coverage: 1.0, strings_created: 0, plucks: 1}
```

即：真实模型输出的 landmark 被记录后，可以在无摄像头的情况下**逐字复现**拨弦事件
（同样的 160 Hz / force 0.07）。`python main.py --record-landmarks PATH` 录的是本机摄像头数据，
只写本地 `logs/`，默认不录、不存视频、不入 Git。

## 12.5 视觉：示波器式振动 + 霓虹分层

模型（`src/vibration.py`）：

```
d(u,t) = A(t) · sin(πu) · [ w0·cos(ωt+φ0) + Σk wk·sin(2πk·u + rk·ωt + φk) ] / Σw
A(t)   = A0 · exp(-decay·(t-t0))
k ∈ {3,7,11}, w = {1.0, 0.34, 0.20, 0.11}, r = {1.0, 0.55, 0.37, 0.28}
```

* `sin(πu)` 在两端**严格为 0**：核心线、4 条拖影、光晕全部锚在同一对端点上（测试逐层验证）；
* 分音有界（`|S| ≤ 1`）、基频主导，空间细节来自 k=3/7/11，**时间频率也被限带**（rk<1）；
* 位移永远沿弦法线（任意角度），没有固定屏幕竖向位移；
* 重触发**相位连续**：新激励继承上一振荡在 t0 的瞬时相位，改音高也不跳变；
* 音高 → 可视频率：`clamp(f/90, 3, 10) Hz`，且 `≤ 0.3·实测FPS`（防混叠）；短弦更快；
* 振幅：轻拨 ~4 px、重拨 ~14 px（720p），并且 `≤ 0.22·弦长`；衰减 3.2/s（0.8–1.2 s 落定）。

渲染分层（`src/renderer.py`）：

| 层 | 实现 |
|---|---|
| 空闲 | 1–2 px 饱和细线 + 克制光晕 + 端点圆点，**无任何振荡** |
| 拨弦 | 亮细核心（沿瞬时波形、两端收窄）+ 4 条相位偏移拖影（透明度递减、按可视周期 1/5 间隔而非固定 12 ms，否则拖影重叠成"香肠"）+ 共享光晕缓冲 |
| 重拨 | 拖影更多更亮、中央白色高光、光晕更强；轻拨更窄更柔 |
| 衰减 | 位移、拖影数量与亮度随 `energy` 平滑衰减，回到空闲细线 |
| 背景可见性 | 核心线下垫 1 px 深色描边，亮背景不会吃掉线条 |
| 性能 | 光晕缓冲 **1/3 分辨率**、只模糊每根弦的包围盒（>4 根时合并为一次），**不做全帧模糊**；强度预先乘进缓冲后用 `cv2.add` 饱和相加（无浮点转换） |

合成参考帧（`python scripts/render_fixtures.py`）：`logs/fixtures/r02_{idle,light,heavy,decay}.png`
以及旧观感对照 `r02_legacy_compare.png`。已肉眼检查：细线、中央展宽、两端不动、轻/重拨差异明显。

**渲染耗时（1280×720，本机实测，逐帧均值/p95）**：

| 场景 | R02 前 | R02 后 |
|---|---|---|
| 空场景 + HUD | 4.4–5.6 ms | **0.58 ms** |
| 10 条空闲琴弦 | — | 4.75 ms |
| 10 条同时振动 | **224 ms**（首个实现） | **12.2 ms** |
| 10 条同时振动 + HUD | — | 13.2 ms |

提升来自三件事：去掉 `thickness=2` 的 HUD 文字（单行 ~1.2 ms → 0.07 ms，改用半透明底板保证可读）；
光晕改为 1/3 分辨率 + 局部模糊；拖影点数和段数精简。
**注意**：这些数字是在本机 load average ≈ 8.8（另一项目的 Docker 虚拟机 175% CPU + 另一个 pytest）
时测的，绝对值偏保守；同一份代码在空闲机器上应更快。

## 12.6 配色

`src/palette.py`：随机起始色相 + **黄金角 137.5077640°** 步进，S=0.95 / V=1.0，正确转 OpenCV BGR。
前 10 条弦的最小两两色相间隔 > 12°，相邻间隔 > 60°（测试验证）；色彩在预览→提交→编辑全程不变；
没有逐帧随机化。可选 `strings.palette` 显式覆盖（默认空）。

## 12.7 手部渲染

* 默认绘制 **MediaPipe 21 点完整骨架**（掌部 + 五指共 20 条连接），细抗锯齿线 + 深色描边、小关节、
  指尖放大、左右手不同颜色；`H` 切换骨架，关闭后仍保留拇指/食指与食指指针等交互标记；
* `D` 为**调试层**（R02 §6 覆盖 LAB-001 §8 的"D=HUD"）：显示关节编号、相位、原始/滤波比值、
  测量空间、证据数、valid+reason、指尖速度、handedness 置信度；
* 量规颜色即状态：`PINCHED`(绿) / `PINCHED?`(琥珀，已确认但当前几何不支持) / `CLOSING` / `OPENING` /
  `OPEN`(灰) / `INVALID`(红，附原因) / `LOST`；**无效时不再显示任何陈旧比值**（`ratio=None`）；
* 丢失的手不绘制骨架（测试用像素计数验证）。

## 12.8 证据与状态

| 项 | 结果 |
|---|---|
| 自动化测试 | ✅ **115 passed**（`python -m pytest tests -q`，2.9 s），新增 29 条：证据计数、warmup、无效样本、3D 不回退、pending intent、loss 优先、振动不变量、渲染层、调色板、骨架/量规 |
| 合成视觉参考帧 | ✅ 已生成并检查（`logs/fixtures/`） |
| 渲染耗时 before/after | ✅ 见 12.5（附负载说明） |
| 候选比较（合成） | ✅ 见 12.2（A vs B vs C；结论仅限合成） |
| 真实模型 → 记录 → replay | ✅ 见 12.4（1 次拨弦复现） |
| 真人标定 | ❌ **NOT RUN**（工具就绪，需要真人） |
| 真实数据阈值判定 | ❌ **INCONCLUSIVE**（无数据，保持临时值） |
| 真人视觉验收（细霓虹线/密集波形/余晖/轻重差异/亮背景可读性） | ❌ **NOT RUN**（合成帧已由实现者检查，不等于真人验收） |
| 真实摄像头 FPS / 端到端延迟 | ⚠️ 本轮未采信：测量时机器被其他项目占满（load ≈ 8.8），`--no-window` 只有 10–14 FPS、推理 46–85 ms，明显是外部负载所致。R02 前的空闲机器基准为 28 FPS 稳态 / 推理 21 ms（见 §6.1 G 行） |
| 音频回归 | ✅ 未改动合成器；`test_audio.py` 12 条全绿，`scripts/verify_audio.py` 仍为 device 模式、0 xrun |

## 12.9 遗留问题

1. **捏合空间的选择没有真实数据支撑**：合成数据里 `world3d` 完胜，但需要真人标定确认（工具已就绪，
   一次 60 秒即可，`python scripts/calibrate_pinch.py`）。
2. **确认延迟**：4/5 证据窗 ⇒ 大约 100–130 ms 才确认；退出 2/3 ⇒ ~70 ms。真人试用时需确认手感。
3. **`PINCHED?` 状态**（已确认但原始几何已张开）只在恢复/抖动边缘出现，UI 上是琥珀色；真人试用后
   可能希望它自动降级为 `OPEN`，需要数据决定。
4. **10 条同时振动时渲染 12 ms**：正常使用（1–3 条）约 1–3 ms，但极端场景会吃掉 1/3 帧预算。
5. **本次未做真实摄像头 FPS 复测**：机器被其他项目占满，数据不可信，等空闲时补测。
6. 光晕层在 1/3 分辨率下非常亮的最大振幅可能出现轻微色带（未在真人背光场景验证）。

---

# 13. R04 修订：多波线霓虹能量弦 + 精细捏合

**任务书**: [LAB-001-R04.md](LAB-001-R04.md)（R04 明确取代 R03；R03 的诊断与"用生产代码出预览"要求一并执行）
**基线**: `f2f86dc`　**分支**: `lab/lab001-virtual-strings`
**测试**: 基线 115 passed → 本轮 **130 passed / 0 failed**

## 13.1 先诊断，再动手（三个问题都有实测根因）

| 用户反馈 | 实测根因（不是"阈值松紧"） |
|---|---|
| 捏合"分辨率粗、反应慢" | 证据窗是**帧数**语义：`4/5 帧` 在 28 FPS 是 143 ms、20 FPS 是 200 ms、10 FPS 是 **400–500 ms**；且没有任何连续量可观察，用户无法判断"还差多少" |
| 光晕基本看不见 | `_mark_dirty()` 用**光晕缓冲（1/3 分辨率）的尺寸**去裁剪**画布坐标**的矩形 → 绝大多数矩形被裁成空，`_dirty` 长期为空，**光晕合成根本没有执行**。R02 里"有 glow buffer 却没有光晕"就是这个 bug（缓冲里有 1821 个非零像素，但从未被合成回画布） |
| 波形不够"密/心电图" | 单条曲线只有 56 个采样点（每 5.4 px 一个）→ 最多承载 ~9 个空间周期；而目标是 12–24 周期，再多就在空间上混叠 |

修复前后同一位置的垂直剖面（距弦 0/2/4 px 的 BGR 蓝通道相对背景）：

```
修复前（R02）： core +96, dy=4 → -110（被黑色描边吃掉）, dy>=6 → 0（无光晕）
修复后（R04）： 光晕横向跨度 38–48 px，暗/中/亮背景下光晕像素 16k–25k，强/弱光晕档位可测差异
```

## 13.2 捏合：时间窗证据 + 连续 `pinch_strength`

**四层概念在代码与报告中分开**（R04 §3.1 要求）：

| 层 | 内容 | 是否参与判定 |
|---|---|---|
| `measurement` | 连续几何量：原始 2D/3D 指距比、手掌尺度、关节角、闭合速度 | 原始值参与（作为证据） |
| `pinch_strength` | `0..1` 的几何接近度 = `clip((exit − raw)/(exit − enter))` + EMA 平滑（0.45） | ❌ **仅观测**：不参与创建/释放，只用于 Debug 与 HUD |
| `interaction_state` | `OPEN / CLOSING / PINCHED / PINCHED? / OPENING / INVALID` | 离散状态机 |
| `events` | `pinch` / `release` / `recovered_open` | 触发创建/编辑/释放 |

**时间窗证据取代帧数证据**（R03 A2 的"bounded age / min samples / max gap"）：

```
enter: 最近 0.20 s 内 ≥3 个有效样本，且其中 ≥75% 低于 pinch_enter
exit : 最近 0.10 s 内 ≥2 个有效样本，且其中 ≥60% 高于 pinch_exit
       样本年龄 > 0.15 s 一律不参与（追踪断点不能提供过期证据）
```

在 28 FPS 下与 R02 的 4/5 帧语义等价（5 个样本要 4 个低）；在低帧率下则被时间上界压住。
`test_confirmation_latency_is_bounded_in_time_not_frames` 用 15/30 FPS 两条流水线验证：确认延迟
不再按帧数线性膨胀。

`pinch_strength` 是**几何接近度指示量**，不是接触概率、不是力；本轮**没有**把它接进交互判定
（R04 §3.1 "本轮不要求彻底改写创建/释放机制"）。

## 13.3 拇指-食指辅助线改为虚线

* 4 px 划 / 4 px 空（按 1280 宽度缩放），1 px 细线、抗锯齿；
* 状态配色：`OPEN` 灰白、`CLOSING` 琥珀、`PINCHED` 绿、`INVALID/LOST` 不画（不是"绿但不确定"）；
* 两端靠得极近时只画一小段，**不会**人为拉长；
* 正常模式不显示数字，`D` 调试层显示 raw/filtered/2D/3D/strength/证据数/valid 原因。

测试证据：`test_gauge_is_dashed_not_a_solid_line` 沿连线逐像素扫描，要求出现 ≥4 段亮区、
亮/暗比例落在 0.2–0.85（实线会接近 1.0）。

## 13.4 多波线振动：1 / 3 / 5 模式

`src/vibration.py::mode_curves()` 返回 N 条共享同一包络与同一对端点的子波线：

| 参数 | 作用 |
|---|---|
| 包络 `sin(πu)^1.25` | 两端严格 0，中部最大；所有子波线共用 |
| 空间密度 `cycles = clamp(len_px/19, 4, 26)` | 300 px 弦 ≈ 16 周期（R03 C1 的建议值） |
| 采样点数 `cycles × 6` | ≥6 样本/周期，杜绝空间混叠（短弦同样成立） |
| 子波线差异 | 相位步进 **2.20 rad ≈ 0.35 个空间周期**、密度 ±28%、振幅权重 1.0/0.72/0.86/0.58/0.74、透明度 1.0/0.55/0.68/0.42/0.52 |
| 双载波 | 主载波 + 2× 周期副载波（权重 0.42）→ 产生 ECG 式振幅拍频，而不是单正弦摆动 |
| 颜色 | 每条子波线是主色的邻近变体（色相 ±9°/层，亮度 0.74–1.0），仍读作"一根弦的内部分层" |

**一个真实的实现 bug**：初版子波线相位步进是 1.15 rad，对 16 周期的载波只有 **2% 个周期**的位移，
三条线几乎完全重合 → 看起来仍是一条粗线。改成 2.20 rad（约 1/3 周期）后才真正读出分层。
`subline_phase_step` 的注释里记录了这件事。

键位：`1`/`3`/`5` 切换模式（默认 **3**，R04 推荐），`G` 切换强/弱光晕，`D` 调试层，`H` 骨架。

## 13.5 光晕与残影（修复后实测）

* **双层光晕**：内层 4 px / σ=1.4（饱和、锐），外层 9 px / σ=4.2（柔和、宽），增益 1.0 / 0.78；
* 两个缓冲都在 **1/3 分辨率**，只对每根弦的包围盒做高斯模糊（>4 根时合并成一次），**从不整帧模糊**；
* 强度预先乘进缓冲、用 `cv2.add` 饱和相加（避免 uint8 截断与浮点转换）；
* 残影：主波线在最近 4 个相位时刻的历史曲线，透明度随能量衰减，间隔是**可视周期的 1/5**而非固定毫秒；
* 修复 `_mark_dirty` 的坐标域错误后，光晕才真正出现在画面上（这是本轮最关键的 bug 修复）。

实测（单根全屏对角弦、重拨、3 线模式）：

| 背景 | 光晕像素（10<Δ≤80） | 垂向跨度 | 强弱光晕总能量 |
|---|---|---|---|
| 暗 (38) | 17,272 | 48 px | 2.40M vs 1.58M |
| 中灰 (128) | 17,934 | 48 px | 1.86M vs 1.24M |
| 亮 (205) | 23,400 | 48 px | 1.43M vs 1.28M |

`test_glow_halo_is_visible_on_dark_mid_and_bright_backgrounds` 在三种背景上断言光晕像素 >600、
垂向跨度 ≥6 px；`test_glow_strength_toggle_changes_emitted_light` 断言强档 > 弱档 ×1.15。

## 13.6 预览产物（全部由生产渲染代码生成）

`python scripts/render_previews.py` → `previews/`（已随本轮提交，5.4 MB，无任何用户影像）：

| 文件 | 内容 |
|---|---|
| `single_line_preview.png` | 1 线模式，合成"摄像头感"背景 |
| `triple_line_preview.png` | 3 线模式（默认） |
| `five_line_preview.png` | 5 线模式 |
| `line_modes_compare.png` | 1/3/5 三图纵向对比（带标签） |
| `backgrounds_compare.png` | 暗 / 摄像头感 / 亮 三种背景下的 3 线模式 |
| `decay_sequence.png` | 重拨后 t=0.05/0.35/0.75/1.4 s 的衰减序列 |
| `line_modes.gif` | 1.6 s 动画：同一条弦 1/3/5 三种模式并排，310 kB |

背景说明：暗/亮为纯色，第三种是**合成**的"摄像头感"背景（渐变 + 柔和光斑 + 平滑噪声）。
**没有提交任何真实摄像头截图**（R03 §8.2 要求）。预览脚本不重写绘图逻辑，直接调用
`Renderer.draw`，与运行时同一条路径。

## 13.7 性能（1/3/5 × 1/10 根弦，含 HUD）

`python scripts/render_previews.py`（1280×720，本机 load avg 3.4，另有其他项目在跑）：

| 模式 | 1 根振动 | 10 根振动 | 10 根静止 |
|---|---|---|---|
| 1 线 | 7.7 ms (p95 9.7) | 21.3 ms (23.8) | 9.8 ms (11.6) |
| 3 线 | 7.7 ms (10.3) | 23.2 ms (25.4) | 10.9 ms (12.7) |
| 5 线 | 11.8 ms (13.6) | 28.2 ms (30.3) | 9.8 ms (11.0) |

* 10 根弦的绝对耗时里含 **HUD 文字**与光晕合并后的整段合成，是极端场景；
* 为此增加了 `vibration.live_line_budget = 4`：同时振动的弦 >4 根时，只有最近的 4 根保留多波线，
  其余降为 1 线（可视化降级，不改交互），把最坏情况从 33.7 ms 压到约 23–28 ms；
* 单根弦（真实使用）在 1/3/5 模式下是 **7.7 / 7.7 / 11.8 ms**，仍在 30 FPS 帧预算内；
* 本机当时 load avg 3.4（另有项目占用），绝对数值偏保守，未做"空闲机器"复测。

## 13.8 证据与状态

| 项 | 结果 |
|---|---|
| 自动化测试 | ✅ **130 passed**（基线 115，新增 15）：时间窗证据/延迟、`pinch_strength`、虚线段间隙、状态配色、子波线端点/包络/密度/混叠/颜色邻近、光晕三背景可见性、强弱光晕差异、1/3/5 键位 |
| 生产代码预览 | ✅ 7 个产物（6 PNG + 1 GIF），见 13.6 |
| 性能数据 | ✅ 见 13.7（附负载说明） |
| 真实摄像头背景下的观感 | ❌ **NOT RUN**（预览用的是合成背景；需要真人对着摄像头确认） |
| 捏合手感（细化后是否"分辨率变细"） | ❌ **NOT RUN**（需要真人连续捏合/松开 20 次） |
| 虚线与琴弦的视觉区分度 | ❌ **NOT RUN**（合成帧已检查，人眼判断未做） |
| 5 线模式"更炫但仍是一根弦" | ❌ **NOT RUN**（同上） |
| 音频/创建/编辑/拨弦回归 | ✅ 全部旧测试仍通过；音频合成未改动 |

## 13.9 仓库修复（影响可运行性）

visionDev 根 `.gitignore` 里有一行 `config.py`（那是他们自己的密钥文件），它同时匹配了
`demo/lab001-virtual-strings/src/config.py` —— 也就是本实验的 **dataclass 配置 schema**。
结果：之前三个提交推上去的分支**缺这个文件，`import src.config` 直接失败，clone 下来跑不起来**。

修复：在 `demo/lab001-virtual-strings/.gitignore` 末尾加 `!src/config.py`
（更深层的 .gitignore 优先级更高），并把文件纳入版本控制。

验证方式：`git archive HEAD demo/lab001-virtual-strings | tar -x -C /tmp/verify_lab`，
在导出目录里直接跑 `pytest tests -q` → **130 passed**（模型由 `scripts/fetch_model.py` 重新下载）。

## 13.10 遗留问题

1. **`pinch_strength` 目前是纯观测**：可用于未来"连续捏合"交互（例如按强度调节端点吸附半径），
   本轮按 R04 要求没有改判定路径。
2. **3/5 线在低振幅时仍略显"糊成一条带"**：子波线振幅权重差只有 28%，如果真人试用觉得层次不够，
   可把 `subline_amplitude` 差值拉大或给每条线加固定的小垂直偏移（属观感调参，非架构问题）。
3. **10 根同时振动 25–30 ms**：已加线数预算降级；若要极限优化，下一步是把多条折线合并成一次
   `fillPoly`/批量绘制，而不是继续加参数。
4. **时间窗证据没有真实数据支撑**：0.20 s / 0.75 是"与 28 FPS 下的 4/5 真实等价"推导出来的，
   仍需真人标定（`python scripts/calibrate_pinch.py`）确认手感。
5. **HUD 常驻**：`D` 现在只切调试层（R02 起如此）；若真人试用觉得 HUD 遮挡，可加一个 HUD 开关。
