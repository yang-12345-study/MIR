# 奖励定义

所有奖励共用同一套物理、观测、动作和终止条件，只改奖励。权重的唯一来源是 `code/reward_candidates.json`。

## 1 奖励项（标签）

奖励项的标签由 `code/reward_trace.py` 在环境源码上自动插桩得到，`code/envs.py` 中的 `KNOWN_TERMS` 列出全部标签。

| 组 | 标签 | 含义 |
|---|---|---|
| 终局 | `R_GOAL` / `R_CAUGHT` / `R_OOB` / `R_CRASH`（仅 Aero） / `R_TIMEOUT` | 到达、被捕、出界、坠地、超时 |
| 终局附加 | `goal_time_w` | 到达时按剩余时间给奖励 |
| 终局附加 | `timeout_dist_w` | 超时时按与目标的距离扣分 |
| A 推进 | `progress_w`、`step_cost` | 目标距离减少量；每步时间代价 |
| B 导引/航路 | `align_w`、`los_rate_goal_w`、`centerline_y_w`、`centerline_z_w` | 速度方向对准目标；目标视线角速度；横向/高度偏离航路 |
| C 规避 | `safety_w`、`danger_dist_penalty_w_p1/p2`、`danger_w_p1/p2` | 最小追逃距离变化；危险区距离惩罚（对两个追踪者分别计算） |
| D 控制代价 | `ctrl_cost`、`jerk_cost_w`、`full_input_quadratic`、`aero_sat_cost`（Aero）、`energy_cost`（Aero） | 加速度代价；指令变化代价；源码中固定的 `0.01·(uy²+uz²)`；气动饱和；能量 |

## 2 基准权重 R00

| 参数 | 3D | Aero |
|---|---:|---:|
| R_GOAL | 1000 | 1000 |
| R_CAUGHT | 220 | 220 |
| R_OOB | 220 | 220 |
| R_CRASH | — | 500 |
| R_TIMEOUT | 500 | 500 |
| goal_time_w | 1500 | 1500 |
| timeout_dist_w | 400 | 400 |
| step_cost | 0.08 | 0.08 |
| progress_w | 2.4 | 2.4 |
| align_w | 1.1 | 1.1 |
| los_rate_goal_w | 0.5 | 0.5 |
| centerline_y_w / centerline_z_w | 0.35 / 0.35 | 0.35 / 0.35 |
| safety_w | 0.1 | 0.1 |
| danger_w | 0.4 | 0.4 |
| danger_dist_penalty_w | 0.5 | 0.5 |
| ctrl_cost | 0.08 | 0.08 |
| jerk_cost_w | 0.08 | 0.08 |
| aero_sat_cost | — | 0.08 |
| energy_cost | — | 0.04 |

## 3 单项权重变化 R01–R09

两个域的改动相同，未列出的参数等于 R00。

| ID | 名称 | 改动 |
|---|---|---|
| R00 | 推进基准 | — |
| R01 | 强推进 | progress_w 3.0 |
| R02 | 推进安全均衡 | progress_w 1.6，danger_w 1.0，safety_w 0.25 |
| R03 | 距离安全 | safety_w 0.55 |
| R04 | 近距离风险抑制 | danger_dist_penalty_w 1.1 |
| R05 | 紧急规避响应 | danger_w 1.2 |
| R06 | 控制经济 | ctrl_cost 0.16 |
| R07 | 动作平滑 | jerk_cost_w 0.24 |
| R08 | 目标航向保持 | align_w 1.8 |
| R09 | 路径回归 | centerline_y_w 0.7，centerline_z_w 0.7 |

## 4 奖励阶梯：从无过程奖励到全过程奖励（O00–P04）

各层逐级叠加奖励项，所有权重都取 R00 的值。`reward_mode` 的取值：

- `outcome`：只给终局分；
- `terms`：每步奖励等于所列标签之和；
- `native`：使用原环境奖励。

| ID | reward_mode | 包含的奖励项 |
|---|---|---|
| O00 | outcome | 只看终局：越界 −R_OOB，坠地 −R_CRASH（Aero），到达 +R_GOAL，被捕 −R_CAUGHT，超时 −R_TIMEOUT；同时满足多个时按此顺序取第一个；其余每步为 0 |
| O01 | terms | 终局各项 + goal_time_w + timeout_dist_w |
| P01 | terms | O01 + A 推进（progress_w、step_cost） |
| P02 | terms | P01 + B 导引/航路（align_w、los_rate_goal_w、centerline_y_w、centerline_z_w） |
| P03 | terms | P02 + C 规避（safety_w、danger_dist_penalty_w_p1/p2、danger_w_p1/p2） |
| P04 | native | P03 + D 控制代价，即完整的 R00 |

- 训练：`python train.py --reward-id O00 ...`（O01–P04 同理）。
- 一致性检查：`verify/verify_ladder.py`、`verify/verify_op.py`。
- 各组每步幅度：`verify/step_rms.py`。

## 5 策略差异奖励（`rewards/strategy/`）

各文件定义 `compute_reward(s, prev, a)`，由 `code/llm_reward_env.py` 加载，用 `code/train_llmr.py --reward-code` 训练。

每步奖励：

```
−step + prog·Δd_goal/10 + safe·Δdmin/10 − danger·max(0, 1 − dmin/1500) − ctrl·(uy² + uz²)/2
```

终止时的奖励：

- 到达：+goal（另加 goal_time·剩余步数/2000）；
- 被捕：−caught；
- 越界或坠地：−oob；
- 超时：−timeout。

基准参数：step 0.05，prog 1，safe 0.5，danger 0.5，ctrl 0.01，goal 1000，goal_time 0，caught 220，oob 220，timeout 500。全部参数见 `rewards/strategy/profiles.json`。

| ID | 名称 | 改动 | 档位 |
|---|---|---|---|
| P01 | balanced | 基准 | 族内锚点 |
| P03 | prog_high | prog 3 | 单项 |
| P09 | caught_high | caught 1000 | 单项 |
| P13 | time_pressure | step 0.3 | 单项 |
| P23 | speed_bonus | goal_time 2000 | 单项 |
| P24 | dense_high | prog 2，safe 1，danger 1 | 单项 |
| P18 | aggressive | prog 3，safe 0，danger 0，caught 100，step 0.2 | 策略 |
| P19 | cautious | prog 0.5，safe 2，danger 2，caught 1000，timeout 100 | 策略 |
| P21 | sparse_prog | step 0，prog 0.25，safe 0，danger 0，ctrl 0 | 策略 |
| P22 | safety_only | prog 0，safe 1，danger 1 | 策略 |

## 6 LLM 编写奖励

- `code/llm_reward_search.py`：多轮搜索，每轮 K 个独立的 LLM 样本各写一个 `compute_reward()`。每个候选用 `train_llmr.py` 在 Easy 上训练，下一轮提示中带上所有候选的代码和 Easy 训练反馈，不向 LLM 提供 Medium/Hard 信息。
- 主要参数：`--k 6 --rounds 3 --budget 10000000 --val-interval 2000000`。
- 环境变量：
  - `ANTHROPIC_API_KEY`
  - `LLM_MODEL`（默认 `claude-opus-5-5`）
  - `SSH_BIN` / `SCP_BIN`（可选）
- `code/llmr_smoke_reward.py` 是接口示例。
