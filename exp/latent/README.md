# EnvRL 训练分支与验收记录

## 版本与隔离

主仓库 [EnvRL](https://github.com/zt-wang19/EnvRL/tree/9efa58e2955d65903d4f6c7eb6824b5313de3fc9) 固定于 `9efa58e2955d65903d4f6c7eb6824b5313de3fc9`，原开发机的本地 tag 为 `envrl-original`。独立原版对照目录为 `../EnvRL-original`，开发分支为 `latent-sp`。远端 main 为脱敏快照，不含主稿。原版提交缺少被忽略的 `verl/utils/dataset/`。开发树从 [verl-agent](https://github.com/langfengQ/verl-agent/tree/20bd331bdbc9026a5668e11362178e10ab7400c8/verl/utils/dataset) 补入 rl_dataset.py、vision_utils.py，包入口只导出 RLHFDataset。原工作树保持原样。原版精确对照须在单独工作树补这项依赖，使用原脚本和原末轮行为，不能与修正后的对照合并统计。

```bash
cd EnvRL-LatentSP
git fetch --no-tags https://github.com/zt-wang19/EnvRL.git 9efa58e2955d65903d4f6c7eb6824b5313de3fc9
git tag envrl-original FETCH_HEAD
git diff envrl-original -- verl/trainer/ppo/core_algos.py
git worktree add --detach ../EnvRL-reference-run envrl-original
mkdir -p ../EnvRL-reference-run/verl/utils/dataset
cp verl/utils/dataset/*.py ../EnvRL-reference-run/verl/utils/dataset/
```

原版 `run_grpo.sh` 默认开启 SP 和 ID，纯 GRPO 需显式置零。该脚本会管理系统 Ray 实例并启用云日志，仅在隔离的 GPU 环境中使用。本机未执行该脚本。

```bash
cd ../EnvRL-reference-run
export ALFWORLD_DATA="$(cd ../alfdata && pwd)"
SP_COEF=0 ID_COEF=0 bash exp/alfworld/run_grpo.sh
SP_COEF=0.2 ID_COEF=0 bash exp/alfworld/run_grpo.sh
SP_COEF=0.2 ID_COEF=0.2 bash exp/alfworld/run_grpo.sh
```

## 本机复跑

工作区已有 `.probe` 虚拟环境，基于 Anaconda Python 3.13.9，复用系统 PyTorch。独立重建时先提供对应平台的 PyTorch 和 torchvision，再按 evidence/cpu-versions.txt 安装测试依赖，另装 fast-downward-textworld 20.6.4、termcolor、PyYAML、tqdm 和 codetiming。macOS 源码编译需要 CMake 3.x。此环境仅用于 CPU 诊断，与官方 CUDA 环境分开。系统的 s3fs 要求更高版本的 fsspec，本实验不访问 S3。

```bash
cd EnvRL-LatentSP
source ../.probe/bin/activate
export ALFWORLD_DATA="$PWD/../alfdata"
MODEL="$HOME/.cache/modelscope/models/qwen--Qwen2.5-0.5B-Instruct/snapshots/master"
export TOKENIZER_JSON="$PWD/../qwen-tokenizer/tokenizer.json"
python -m examples.data_preprocess.prepare --mode text --train_data_size 16 --val_data_size 128 --local_dir data/alfworld
python -m exp.latent.probe
python -m exp.latent.splits > /tmp/study-tasks.tsv
cmp /tmp/study-tasks.tsv evidence/tasks.tsv
python -m pytest -q exp/latent/test_study.py
python -m exp.latent.controls "$MODEL"
python -m exp.latent.pilot "$MODEL"
CONFIG_ONLY=1 bash exp/alfworld/run_study.sh VP
```

数据来自 ALFWorld 官方 [TextWorld 游戏](https://github.com/alfworld/alfworld/releases/download/0.4.0/json_2.1.2_tw-pddl.zip) 和 [轨迹元数据](https://github.com/alfworld/alfworld/releases/download/0.2.2/json_2.1.1_json.zip)，均解压到 ALFWORLD_DATA。evidence/checksums.txt 记录游戏、轨迹、权重、分词器和划分校验值。pilot_train_ids.txt 固定收录 39 个诊断涉及的训练实例。其余实例按带 validation 前缀的 ID 哈希选验证集，保持总量约 10%。清单含 3198 训练、355 验证、134 官方 valid_unseen。未用测试集回报选择参数。默认小跑固定使用前 128 个验证实例。

## 实测范围

- evidence/facts.jsonl 记录真实 reset 和逐步字段、对象 ID、前后差集。第一次开门有变化，重复打开无变化。终局 move 的 holds 删除、inreceptacle 新增。当前 TextWorld PDDL 按需将完整内部事实映射成人类可读变量，默认 EnvRL 封装未请求 facts。仅训练且需要评分时开启。TextWorld 批环境默认关闭自动重置。若换自动重置后端，须验证最终状态快照后再启用标签。
- 只对已核验的 opened、holds、inreceptacle 启用缺失即假，要求对象存在。PDDL 将容器和表面统一为 inreceptacle。isclean、ishot、iscool、ison 仅保留有明确证据的标签。未实现 text_verified。脚本使用英文目标的字面匹配，未覆盖全部同义词。新查询不读事实，privileged 标签只进结果头。策略输入模板未增加字段。
- evidence/controls.jsonl 在同一训练游戏使用脚本走到最后一步，Qwen2.5-0.5B-Instruct 在两个动词中采样，模板补参数。8 条真实结果上调用官方优势与裁剪损失。R、EnvRL-SP、EnvRL、T、V 分别从同一权重更新最后一个块的 q_proj，V 另更新预测头。EnvRL 使用仓库消息和整段 LM 损失，T 只监督独立序列中的反馈。未走 Ray、vLLM 或完整在线训练。
- evidence/pilot.jsonl 为首次 CPU 诊断，耗时 127.97 秒，进程峰值 RSS 约 4.04 GiB。历史 F 128、Q 40 个真实脚本动作。另用 128 个脚本分数校准，固定尺度 0.2464081。下一组只采样 open/close 两个动词，环境执行完整命令。只给采样动词计策略损失。8 条全失败轨迹上执行一次 GRPO + 向量 SP 更新，训练最后一个 Transformer 块和预测头。按轨迹 ID 联查 score 与 trace，可见命令、跨度、标签、Q、损失、B、掩码与优势。默认步长下所有 B 均负，两个相对较优样本加约 0.03178，其余各减约 0.01059。没有证据表明探索提高成功率。
- evidence/pilot-offline.jsonl 为带离线扫描的复跑，含 η 为 0.001、0.01、0.1 的单组检查及自身拟合诊断。perm 行保留置换前原始 B，置换只作用于分配。这个小组不足以估计独立诊断集相关性。0.1 下损失明显放大，不据此调参。两次小跑的 SDPA 警告保存在 stderr。未将其中任一历史池、中心、尺度或参数转入正式训练。
- evidence/tests.txt 记录测试。原版对照仅对给定 logprob 输入的 GRPO 优势和裁剪损失要求零误差。含真实 Qwen 分词、随机小 Qwen 因果前缀与梯度、真实仓库包装器、合成分组与恢复测试。未验证多 GPU 前向、旧策略 logprob 端到端一致性、FlashAttention 隔离和 GPU 吞吐。evidence/preflight/train.log 记录 R 入口在 CUDA 检查处停止，无 GPU checkpoint。

## 训练接入和后续运行

从主 README 的 ALFWorld 安装段建立单独 Linux CUDA 环境，使用 Python 3.12、torch 2.6.0 cu124、flash-attn 2.7.4.post1、vLLM 0.8.5、可编辑仓库和 ALFWorld。设置 ALFWORLD_DATA 和 MODEL_PATH。使用本地固定快照路径。先跑单轮记录最大显存、采样与重编码耗时、标签覆盖、Q 资格和激活率。以下命令均从开发树根目录执行。GPU 命令未实跑。

```bash
for arm in R EnvRL EnvRL-SP T V P VP VP-perm VP-self V-shadow V-raw V-mean
do
  NUM_GPUS=1 MICRO=1 STEPS=1 HORIZON=2 bash exp/alfworld/run_study.sh "$arm" || break
done
```

启动器默认控制台日志，不管理已有 Ray 集群。单步 EnvRL 关闭余弦衰减，避免原版第一步系数直接为零。R 沿用 EnvRL 的 KL、无效动作惩罚和逐行 GRPO 归约。对照组共用修正后的当步反馈和划分。向量模式复用不更新的参考模型，在四分之三深度读取反馈均值。中心取首个有有效反馈的训练批并固定。策略取最终 norm 输入，在有梯度的原前向按 e−1 读取，支持普通 padding 和去 padding 索引。仅支持静态微批和序列并行度 1。独立头梯度跨 rank 同步，按有效样本数缩放，独立裁剪。训练 driver 在官方 GRPO 完成后按轨迹加有界优势，只加一次。F/Q 仅在策略更新后提交。仅使用训练前缀重算旧策略特征，事实不进入模型。每条独立编码调用一次 FSDP 根前向，长序列成本需要实测。

下列是资源评估完成后的命令模板。预算和 STEPS 上限由实测确定。先在独立调参种子逐一比较 WEIGHT 为 0.01、0.1、1，给每个试验不同 OUT。正式运行前锁定每组配置。TEST_FREQ=0 按交互预算十分位评测，跨多个阈值只取一次实际检查点。

```bash
for seed in 11 23 37 53 71
do
  SEED="$seed" NUM_GPUS="${GPUS:?}" MICRO="${MB:?}" STEPS="${LIMIT:?}" BUDGET="${ACTIONS:?}" \
  WEIGHT="${LAMBDA:?}" TEST_FREQ=0 VALIDATE_FIRST=True SAVE_FREQ=999999 \
  bash exp/alfworld/run_study.sh "${ARM:?}" || break
done
python -m exp.latent.report "$ACTIONS" checkpoints/study/*/curve.jsonl
```

原路径同配置加 RESUME=auto 可尝试续跑。检查点路径 `checkpoints/study/<arm>-<seed>/global_step_<n>/`。driver.pt 保存中心、历史池、结果头和优化器、校准、私有随机流与动作数，actor/prediction.pt 保存预测头和优化器。只加载可信本地断点。未验证恢复后的环境游标、采样 RNG 和跨机文件同步，不能承诺逐位重放。汇总器拒绝不满预算的曲线，输出截断 AUC 和种子配对 t 区间。

**未运行** 所有正式组、完整原版复现、长期学习曲线、官方未见场景评测、独立诊断集评分、跨情境干扰实验。V-shuffle、V+ID、V-label 等扩展未实现，遵循用户要求未加入重新组内标准化的 VP-mix。当前证据不足以确定正式规模或作出方法优劣结论。
