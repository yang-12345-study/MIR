# SDRL 全流程：无过程 + 有过程两个底层专家（PPO / SAC / TD3）

代码在 `sdrl/`。每个“算法 × 域”选一对底层专家：一个用无过程奖励 O01 训练，一个用有过程奖励 P04 训练（定义见 [rewards.md](rewards.md) 第 4 节）。在这一对专家之上训练高层切换器，然后对它做消融、对比和多种测试集评测。

## 1 底层专家对

挑选条件：

- 两个专家来自同一算法、同一域、同一动作结构（`pn_residual`），优先选同一种子；
- 一个是无过程 O01，一个是有过程 P04；
- 在 Hard 1000 上，两者的并集成功率（oracle）要高于 50%；
- 满足以上条件时，取并集相对较强专家的增益最大的一对（`analysis/ladder/best_pair.py`）。

| 算法 | 域 | 无过程专家 | 有过程专家 | 训练脚本 |
|---|---|---|---|---|
| PPO | 3d | `3d_O01_pn_residual_s0` | `3d_P04_pn_residual_s0` | `code/train.py`，50M 步 |
| PPO | aero | `aero_O01_pn_residual_s2` | `aero_P04_pn_residual_s2` | 同上 |
| SAC | 3d | `SAC_AHZ_3d_O01_pn_residual_s0` | `SAC_AHZ_3d_P04_pn_residual_s0` | `code/train_offpolicy_fix.py`，变体 AHZ |
| SAC | aero | `SAC_AHZ_aero_O01_pn_residual_s0` | `SAC_AHZ_aero_P04_pn_residual_s0` | 同上 |
| TD3 | 3d | `TD3_AHR_3d_O01_pn_residual_s0` | `TD3_AHR_3d_P04_pn_residual_s0` | `code/train_offpolicy_fix.py`，变体 AHR |
| TD3 | aero | `TD3_AHR_aero_O01_pn_residual_s0` | `TD3_AHR_aero_P04_pn_residual_s0` | 同上 |

- SAC / TD3 的变体和完整命令见 [protocol.md](protocol.md) 第 3.2 节。
- 专家参数冻结，不随高层训练更新。
- 元状态里的专家价值：PPO 用 V(s)；SAC / TD3 用 Q1(s, μ(s))，即专家自己动作的 Q 值。

## 2 主 SDRL（高层切换器）

| 项 | 设置 |
|---|---|
| 输入（元状态） | 观测 O ‖ 两个专家的动作 [a0, a1, a1−a0] ‖ 价值 [V0, V1, V1−V0] ‖ 记忆 [上一次所选专家的 one-hot, d_t/D] ‖ 切换率 ρ_t |
| 动作 | 离散，选专家 0（O01）或专家 1（P04） |
| 决策周期 | 5 个物理步（所选专家在这 5 步里每步按最新观测重新计算动作） |
| 高层奖励 | 终局 ±1（到达 +1，其余结局 −1） |
| 训练档 | 只用 Medium，场景随机采样 |
| 预算 | 2000 万物理步，16 个并行环境 |
| 算法 | PPO，rollout 256，batch 512，10 epoch，学习率 3e-4，γ 0.999，GAE λ：3d 0.99 / aero 0.95，ent 0.01，网络 256×256 |
| 归一化 | VecNormalize（观测；PPO 还归一化奖励） |
| 开发集 | 每 100 万步在 256 个 Medium 开发案例上评测一次 |
| 选点 | 开发集成功数最高；相同时取平均回报高的；再相同取更早的检查点。不使用 Hard |
| 测试 | Hard 1000 |
| 种子 | 0、1、2 |

- d_t 是当前专家已连续被选的决策次数，D = ceil(2000 / 决策周期)；ρ_t = 已切换次数 / max(t, 1)。
- 全部配置由 `sdrl/make_jobs.py` 生成，参数以该文件为准。

## 3 消融与对比方法

每种方法只改下表列出的设置，其余与主 SDRL 相同，各跑 3 个种子。

| 名称 | 改动 |
|---|---|
| `value` | 输入只有观测 + 动作 + 价值 |
| `novalue` | 输入只有观测 + 动作 |
| `state` | 输入只有观测 |
| `h1` / `h10` | 决策周期 1 / 10 步；γ、λ 按 0.999^(h/5)、λ^(h/5) 换算，rollout 1280/h |
| `wide512` | 网络 512×512 |
| `noisy` | 训练时加 N1 观测噪声 |
| `longgae` | GAE λ：3d 0.999 / aero 0.99 |
| `rhybrid` | 高层奖励 = 0.2 × 该决策内的环境奖励之和 + 500 × 终局 ±1 |
| `rneutral` | 高层奖励 = 该决策内的环境奖励之和 |

- 环境奖励指 `code/cps_protocol.json` 里的 `fixed_cps_reward`（R00 权重），与两个专家各自的训练奖励无关。
| `softmoe` | 连续动作 α ∈ [0, 1]，执行两个专家完整动作的加权和 |
| `duration` | 8 个离散动作 = 2 个专家 × 持续 {1, 5, 10, 20} 个物理步，持续期间不能中途更换 |
| `dqn` | 共享 Q 网络的 DQN：学习率 1e-4，buffer 1e5，learning_starts 1000，batch 256，每 4 次决策 1 次梯度更新，目标网络每 1000 步更新，ε 在前 20% 预算内降到 0.05 |
| `bcppo` | 先用 BC 门控初始化策略，再按主 SDRL 设置训练 |

不训练的对照：

| 名称 | 说明 |
|---|---|
| 固定 O01 / 固定 P04 | 整局只用一个专家 |
| 仅 PN | 残差恒为 0 |
| 固定融合 `blend:α` | 两个专家完整动作按固定权重 α 加权（α 为 P04 的权重），默认 0.5 |
| 首次保持（hold） | 训练好的切换器只做第一次选择，之后整局保持 |

离线基线（`sdrl/offline.py`，教师 = 同种子的主 SDRL）：

- 数据只来自 Medium：
  - 教师数据 300 局，按教师选择执行；
  - 评分数据 450 局，每局随机用专家 0、专家 1、随机切换器或教师执行。
- 拟合的模型：
  - BC：MLP；
  - 教师决策树；
  - MC 回报评分器：单个、5 个投票、5 个求平均（bootstrap）。
- 模型超参数和评分标签的定义写在 `offline.py` 开头的说明里。
- 闭环选择规则见 `offline_policies.py`。

## 4 评测

`sdrl/eval_suite.py --suite`：

| 名称 | 内容 |
|---|---|
| `hard` | Hard 1000 |
| `hold` | Hard 1000，切换器只做第一次选择 |
| `c16` | C00–C15 共 16 个案例库，每个 1000 案例（`sdrl/banks/`）。C00 与 C15 用原始划分；C01–C14 用 `resolved_scenario` 并恢复随机数状态 |
| `noise` | Hard 前 500 个案例，观测噪声 N0–N3（`sdrl/noise_spec.json`，标准差倍数 0 / 1 / 2 / 4） |
| `opponents` | Hard 1000，追踪者换成 14 种导引律配置（`sdrl/opponents.py`，O0 为环境默认 PN3） |

- 每个评测输出逐案例的成功向量，配对比较都在同一批案例上进行。
- 复现检查：`gate.py check` 让切换器环境强制只用一个专家跑 Hard，结果必须与该专家单独评测（`code/eval_hard.py`）的 Hard 向量逐案例一致。

## 5 运行

目录约定（`make_jobs.py` 按此生成配置）：

```
<root>/
  code/                     本仓库 sdrl/ 的内容
  experts/<PPO|SAC|TD3>/<专家名>/selected/   model.zip、vecnormalize.pkl
  hard_vectors/<算法>_<域>.json              两个专家的 Hard 成功向量（复现检查用，由 eval_hard.py 得到）
```

环境变量：

- `RC_CODE`：指向本仓库的 `code/`（环境、PN 指令和案例集都从这里读）；
- `PYTHONPATH`：包含 `<root>/code`；
- 离线基线另需 scikit-learn 1.7.2。

命令（都在 `<root>/code` 下运行）：

```
python make_jobs.py <root>                                    # 写出 configs/ 和 queue/jobs_full.json
python gate.py check --config ../configs/ppo_3d_meta_s0.json --vectors ../hard_vectors/ppo_3d.json --out check.json
python gate.py train --config ../configs/ppo_3d_meta_s0.json  # 训练、选点并测 Hard
python eval_suite.py --config ../configs/ppo_3d_meta_s0.json --chooser selected --suite c16 --out ../evals/ppo_3d_meta_s0/c16_gate.json
python offline.py build --config ../configs/ppo_3d_meta_s0.json --out ../offline/ppo_3d_meta_s0
```

- 批量运行：把 `make_jobs.py` 生成的任务表放进队列目录，用 `rcqueue2.py` 执行。它按任务的 `needs` 处理依赖，例如评测等对应训练完成后才开始。
- 汇总：
  - `analysis/sdrl/pack.py` 把一台机器上的结果打包成一个 json；
  - `analysis/sdrl/final_tables.py` 和 `analysis/sdrl/summarize.py` 读取这些包，出表。
