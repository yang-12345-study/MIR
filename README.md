# MIR：多专家追逃中的奖励互补性

本仓库研究这样一个问题：在同一个追逃任务里，用不同奖励（以及不同种子、动作结构、算法）训练出来的底层专家，彼此之间是否互补，互补又来自哪里。

在此基础上，对 PPO、SAC、TD3 各选一对互补的底层专家（一个用无过程奖励训练，一个用有过程奖励训练），在它们之上训练高层切换器（SDRL），并做消融、对比和多种测试集评测。

仓库内容为环境、训练、评测和分析代码，以及实验参数和案例集。

## 目录

```
code/                    训练与评测（运行时的工作目录）
  source/                冻结的 3D / Aero 追逃环境源码与原始配置
  envs.py                专家环境封装：奖励选择（native / outcome / terms）、PN 残差、场景注入
  reward_trace.py        给环境奖励的每一项打标签（插桩）
  reward_candidates.json 奖励定义：R00–R09、奖励阶梯 O00–P04
  train.py               PPO 专家（Easy，50M 步）
  train_offpolicy.py     SAC / TD3 专家
  train_offpolicy_fix.py SAC / TD3 修复版：越界吸收、N 步回报、残差置零、critic 预热
  train_cur.py, train_offpolicy_cur.py, curriculum_env.py   任务难度课程（奖励不变）
  train_llmr.py          用代码形式的奖励函数训练 PPO 专家（策略差异奖励、LLM 奖励）
  llm_reward_env.py      代码形式奖励函数的加载与封装
  llm_reward_search.py   LLM 编写奖励的多轮搜索
  eval_hard.py           Hard 1000 案例评测
  eval_perturb.py        扰动稳定性评测
  rcqueue.py, eval_watch.py   单机负载感知任务队列与自动评测
  *_cases.json, *protocol.json  案例集与协议参数
rewards/strategy/        策略差异奖励 P01–P24（选取的 10 个）及其参数
sdrl/                    SDRL 全流程：在一对无过程 + 有过程专家之上训练高层切换器，含消融、对比和评测
  gate.py, gate_env.py   切换器训练（PPO 离散 / Soft MoE / 专家+持续时间 / DQN）与环境
  eval_suite.py          Hard、首次保持、C16、观测噪声、追踪者导引律
  offline.py, offline_policies.py   离线基线（BC、决策树、MC 评分）
  make_jobs.py, rcqueue2.py         全部配置与任务表、带依赖的任务队列
  banks/                 C00–C15 案例库
analysis/
  oracle/                并集增益与配对族统计
  perturbation/          噪声互补与结构互补的分解
  exploitable/           由初始状态可预测的互补（分类器选择专家）
  inert_terms/           训练中的惰性奖励项与有效奖励差异
  checkpoints/           同一次训练中不同检查点之间的互补
  difficulty/            互补性随难度档的变化
  ladder/                奖励阶梯：无过程 + 有过程配对的互补、扰动分解、最强配对挑选
  exp2/                  策略差异奖励的互补
  curriculum/            课程学习专家与原阶梯专家的对比
  sdrl/                  SDRL 全流程结果的打包与出表
verify/                  奖励阶梯的一致性检查、N 步缓冲单元测试
scripts/                 任务生成（gen_jobs.py）、批量扰动评测、课程版与修复版训练脚本的生成器
docs/                    奖励定义、实验协议、SDRL 全流程
```

## 依赖

- Python 3.10
- numpy 1.26
- gymnasium 1.0
- stable-baselines3 2.4
- torch 2.x（CPU 即可）
- 画图另需 matplotlib
- LLM 奖励搜索另需 anthropic

```
pip install -r requirements.txt
```

## 用法

以下命令都在 `code/` 下运行。

PPO 专家：

```
python train.py --domain 3d --reward-id R00 --structure direct --workers 8 --seed 1 --output runs/PPO/3d_R00_direct_s1
```

奖励阶梯，把 `--reward-id` 换成 O00 / O01 / P01 / P02 / P03 / P04：

```
python train.py --domain aero --reward-id O00 --structure pn_residual --workers 8 --seed 1 --output runs/PPO/aero_O00_pn_residual_s1
```

SAC / TD3：

```
python train_offpolicy.py --algo SAC --budget 10000000 --gradient-steps 2 --domain 3d --reward-id R00 --structure direct --workers 8 --seed 0 --output runs/SAC/3d_R00_direct_s0
```

策略差异奖励：

```
python train_llmr.py --domain 3d --reward-id R00 --structure direct --reward-code ../rewards/strategy/P18.py --tag P18 --workers 8 --seed 0 --output runs/PPOP/3d_P18_direct_s0
```

Hard 评测：

```
python eval_hard.py --algo PPO --domain 3d --structure direct --model-dir runs/PPO/3d_R00_direct_s1/selected --out eval/PPO/3d_R00_direct_s1.json --workers 8
```

扰动评测：

```
python eval_perturb.py --algo PPO --domain 3d --structure direct --model-dir runs/PPO/3d_R00_direct_s1/selected --out perturb/3d_R00_direct_s1.json --workers 8
```

分析脚本以评测输出为输入，用法写在各脚本开头的说明里。例如：

```
python analysis/perturbation/analyze_perturb.py <扰动评测输出目录> <输出前缀>
```

课程版与修复版专家的命令见 `docs/protocol.md` 第 3.1、3.2 节，例如：

```
python train_cur.py --domain 3d --reward-id O01 --structure direct --workers 8 --seed 0 --output runs/PPOC/3d_O01_direct_s0
```

SDRL 全流程（`sdrl/`，目录约定和环境变量见 `docs/sdrl.md` 第 5 节）：

```
python make_jobs.py <root>
python gate.py train --config ../configs/ppo_3d_meta_s0.json
python eval_suite.py --config ../configs/ppo_3d_meta_s0.json --chooser selected --suite c16 --out ../evals/ppo_3d_meta_s0/c16_gate.json
```

多机批量训练时，先按 `scripts/hosts.example.json` 写出机器列表，再用 `scripts/gen_jobs.py` 生成每台机器的 `jobs.json` 和 `host.json`。把 `code/rcqueue.py` 和这两个文件放进同一个队列目录，在该机器上运行。

## 说明文档

- [docs/rewards.md](docs/rewards.md)：奖励项、R00–R09、奖励阶梯 O00–P04、策略差异奖励、LLM 编写奖励。
- [docs/protocol.md](docs/protocol.md)：难度档、数据划分、训练与选择（含任务难度课程、SAC / TD3 修复版）、评测、互补性指标。
- [docs/sdrl.md](docs/sdrl.md)：SDRL 全流程，包括底层专家对、主 SDRL 设置、消融与对比方法、评测集和运行方法。

## 未包含

- 训练得到的模型权重
- 评测向量、分析输出、图表和论文稿件
- 各机器的部署配置与运行日志
