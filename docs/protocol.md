# 实验协议

## 1 任务与难度档

- 逃逸者 1 个，追踪者 2 个（比例导引，N=3）。逃逸者要在不被捕获、不越界（Aero 还要不坠地）的前提下到达目标球。
- 有两个域：
  - `3d`：点质量运动学；
  - `aero`：带气动的三维飞行，巡航高度 2500 m。
- 有两种动作结构：
  - `direct`：策略直接输出加速度；
  - `pn_residual`：在 PN 指令上叠加残差，参数见 `reward_candidates.json` 的 `pn_configuration`。
- 每个难度档的场景都从下列区间采样：`diff` 追踪者速度系数，`yaw` 初始航向偏角（°），`px` 追踪者前置距离（m），`gx` 目标距离（m）。采样器在 `code/source/sns_base_env.py` 的 `BANDS`，`xhard` 的定义在 `analysis/difficulty/eval_band.py` 的 `XHARD`。

| 档 | 3D diff | Aero diff | yaw | px | gx |
|---|---|---|---|---|---|
| Easy | 0.86–0.94 | 1.05–1.15 | 10–45 | 3000–3800 | 7500–8500 |
| Medium | 0.94–1.00 | 1.15–1.22 | 30–60 | 3600–4200 | 8000–9000 |
| Hard | 1.00–1.08 | 1.22–1.32 | 45–75 | 3800–4500 | 8500–9500 |
| XHard（外推） | 1.08–1.16 | 1.32–1.42 | 60–90 | 4000–4800 | 9000–10000 |

## 2 数据划分

| 用途 | 档 | 文件 | 每域案例数 |
|---|---|---|---:|
| 专家训练（随机场景） | Easy | — | — |
| 专家检查点选择 | Easy | `code/reserved_validation_cases.json` | 256 |
| 冒烟测试 | Easy | `code/development_cases.json` | 64 |
| 选择器（CPS）训练与开发 | Medium | `code/cps_protocol.json` 中的种子规则 | 256（开发） |
| 最终测试 | Hard | `code/hard_cases.json` | 1000 |
| 难度分析 | Easy / Medium / XHard | `analysis/difficulty/band_cases.json` | 各 1000 |
| 可利用互补分析 | Medium | `analysis/exploitable/medium_cases.json` | 1000 |

- 每个案例由 `scenario_seed`（场景几何）和 `reset_seed`（逃逸者初始 y/z 等）唯一确定，动力学是确定性的。
- `hard_cases.json` 的 sha256 为 `578344309420163af61457969eb9b09fbf6da1170a5a9e04d4029294d0b288d6`，评测脚本会校验这个值。
- 各案例集的种子范围互不重叠。

## 3 专家训练

| 项 | PPO（`train.py` / `train_llmr.py`） | SAC / TD3（`train_offpolicy.py`） |
|---|---|---|
| 物理步数 | 50M | 10M |
| 并行环境 | 8 | 8 |
| 网络 | pi/vf 256×256 | pi/qf 256×256 |
| 学习率 | 3e-4 | 3e-4 |
| γ | 0.999 | 0.999 |
| 其他 | rollout 32768 步/更新，batch 512，10 epoch，GAE λ 0.95，ent 0.004，max_grad_norm 0.5 | buffer 1e6，batch 256，τ 0.005，learning_starts 1e4，gradient_steps 2；TD3 动作噪声 σ 0.1 |
| 归一化 | VecNormalize，各专家独立统计 | 同左（reward 归一化可关） |
| 检查点 | 每 0.5M 步 | — |
| 验证 | 每 5M 步，256 个 Easy 验证案例 | 每 1M 步，同一验证集 |
| 选择 | 验证成功数最高者，平局取更早的检查点 | 同左 |

- 种子：0/1/2。专家编号为 `<域>_<奖励>_<结构>_s<种子>`。
- 训练和选择都不接触 Medium/Hard。
- `train_offpolicy.py` 只支持 R00–R09。奖励阶梯 O00–P04 用 `train.py`，策略差异奖励和 LLM 奖励用 `train_llmr.py`。

## 4 评测

- `code/eval_hard.py`：Hard 1000 案例/域。确定性动作，最多 2000 步，任务奖励固定为 R00；`pn_residual` 与 PN 指令合成。输出逐案例的成功向量。
- `code/eval_perturb.py`：与 `eval_hard.py` 同一路径。场景注入后，对逃逸者初始横向/垂向位置和航向加上配对扰动：
  - 第 j 次扰动、案例 c 使用 `rng([case_id, j, 7771])`，所有专家看到的扰动后初始状态完全相同；
  - j=0 不扰动，必须与 `eval_hard.py` 一致；
  - j=1–4 为 micro：σ_pos 10 m，σ_heading 0.25°；
  - j=5–8 为 small：σ_pos 50 m，σ_heading 1°。
- `analysis/difficulty/eval_band.py`、`analysis/exploitable/eval_band.py`：评测路径相同，只换案例集和难度档。
- `analysis/checkpoints/ckpt_eval.py`：对训练过程中的检查点做 Hard 评测，默认取 5M、10M…50M。

## 5 互补性指标

对同一域的两个专家 X、Y，基于逐案例成功向量计算：

- 成功率 SR_X、SR_Y。
- 并集成功率 U = P(X 或 Y 成功)。
- 并集增益 G = U − max(SR_X, SR_Y)。
- φ：两个成功向量的逐案例相关系数。
- 归一化增益 = G / min(1 − SR_max, SR_min)。

配对族（同域，同一配对族内列举全部合格的配对）：

| 族 | 相同 | 不同 |
|---|---|---|
| S | 算法、奖励、结构 | 种子 |
| R | 算法、结构、种子 | 奖励 |
| RS | 算法、结构 | 奖励和种子 |
| A | 算法、奖励、种子 | 结构 |
| AB | 算法、种子 | 奖励和结构 |
| ALG | 奖励、结构、种子 | 算法 |

扰动分解（`analysis/perturbation/analyze_perturb.py`）：

- **G**：在配对扰动上取平均的并集增益。
- **结构增益 Gs**：交叉拟合。每个案例按其余扰动上的成功次数选专家（平局取总体成功率高者），在留出的那次扰动上计分，各折取平均后减去 max(SR)。
- **噪声增益 Gn** = G − Gs。
- **自配对增益**：同一专家在不同扰动之间的并集增益，作为噪声下限。

置信区间做两种 bootstrap：

- 按案例重抽样，B=1000；
- 按配对重抽样。

可利用互补（`analysis/exploitable/`）：

- 只用 t=0 的观测和场景几何特征，判断每个案例上哪个专家更好；
- 交叉验证版与"Medium 上训练分类器、Hard 上只测一次"版并列。
