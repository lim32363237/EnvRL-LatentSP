# EnvRL · Latent SP 与 Target Prediction Gain

基于 [EnvRL 9efa58e](https://github.com/zt-wang19/EnvRL/tree/9efa58e2955d65903d4f6c7eb6824b5313de3fc9) 的 ALFWorld 训练实验。策略在实际执行命令的最后一个 token 预测环境反馈。独立结果头使用训练侧事实，在历史 Q 上测量虚拟更新带来的损失变化。探索优势加在 GRPO 之后，不再次标准化。

**当前验证范围**　真实 TextWorld 游戏、Qwen2.5-0.5B 受限动作 CPU 单步更新、18 项测试和 12 组配置解析。完整 CUDA、FSDP、vLLM 训练及正式效果比较尚未验证。[原始记录](evidence/)和[方法与限制](exp/latent/README.md)可供核查。上游 README 中的成功率属于原论文。

## 在 Linux 服务器上检验

使用有仓库读取权限的 GitHub 账号。需要 Python 3.12、venv、编译工具链、curl、unzip 和可访问 PyPI、PyTorch、GitHub Releases、ModelScope 的网络。以下命令在 CPU 上完成检验，无需下载模型权重。

```bash
git clone https://github.com/lim32363237/EnvRL-LatentSP.git
cd EnvRL-LatentSP
python3.12 -m venv .venv
source .venv/bin/activate
bash exp/alfworld/install_server.sh cpu
bash exp/alfworld/verify_server.sh
```

已有兼容环境时只运行最后一步。首次运行下载并核对官方文本游戏、元数据和分词器，默认解压至仓库同级的 `../alfdata`。可先导出 `ALFWORLD_DATA` 和 `TOKENIZER_JSON` 指向已有资源。离线时将 [校验清单](evidence/checksums.txt) 中的两个 ZIP 和 tokenizer.json 放入仓库的 `.study-cache/`。检查脚本会比对 3687 条任务记录，运行真实 facts 探针、测试及各组 Hydra 配置解析。结果保存在 `.study-cache/`，以 `Verification complete` 结束。不会启动 Ray 训练或上传日志。

## 可选的 GPU 单轮检查

使用单独的 Linux NVIDIA 环境，需兼容 CUDA 12.4 的驱动、工具链、nvcc 和支持 FlashAttention 2 的显卡。安装脚本沿用上游的 torch 2.6.0 与 vLLM 0.8.5 组合，尚未在 GPU 主机验证安装。先检查可用磁盘、主存、显存和 Ray 资源。

```bash
python3.12 -m venv .venv-gpu
source .venv-gpu/bin/activate
bash exp/alfworld/install_server.sh gpu
bash exp/alfworld/verify_server.sh
nvidia-smi
export MODEL_PATH=Qwen/Qwen2.5-1.5B-Instruct
export NUM_GPUS=1 MICRO=1 STEPS=1 HORIZON=2 VAL_SIZE=2
bash exp/alfworld/run_study.sh R
```

可用本地权重路径替换 MODEL_PATH。脚本默认每轮 16 个任务，每任务 8 条轨迹。先看 `checkpoints/study/R-11/train.log` 和 `global_step_1/actor/`，按实测资源再决定是否扩大规模。单轮 P 或 VP 只检查冷启动，不能验证在线探索收益。

| 参数 | 实验 |
|---|---|
| R | 纯 GRPO |
| EnvRL-SP、EnvRL | 上游文本 SP、SP + ID |
| T、V | 独立序列的反馈 token 监督、冻结向量监督 |
| V-raw、V-mean | 取消中心化、动作正文均值 |
| P、VP | 单独 TPG、向量监督叠加 TPG |
| VP-perm、VP-self、V-shadow | 置换分数、自身拟合、只评分 |

## 版本和目录

- [实验入口](exp/alfworld/run_study.sh) · [训练模块](exp/latent/) · [上游说明](UPSTREAM.md) · [许可证](LICENSE)
- 主分支为本地开发提交 `7f4901a07d18f88cd660b8637498294b2a7e68f9` 的服务器快照。上游两处疑似密钥注释已移除，原始 Git 历史保留在开发机。原始 GRPO 核心文件按固定 SHA256 验收。
- 保留 ALFWorld 文本环境与训练源代码。不包含上游捆绑的 WebShop JDK、ChromeDriver 和 THOR 三维场景 .npy 文件。若需这些组件，参阅上游固定版本。权重、游戏压缩包、论文主稿与本地凭据未上传。
- 上游缺失的 RL 数据集模块来源为 [verl-agent 20bd331](https://github.com/langfengQ/verl-agent/tree/20bd331bdbc9026a5668e11362178e10ab7400c8/verl/utils/dataset)。
