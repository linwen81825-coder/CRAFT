# 三个联邦 MoE 方法的源码核对

独立入口为 `algorithms/source_recheck.py`。原 `trec_baselines.py` 和 `run_comparisons.py` 仍运行旧版。新方法保留 SwitchSmall8 的结构、共享超参数、数据划分函数、客户端采样、优化器和全局测试集。实现均属于文本适配，不能称为原任务的完整复现。

## 复现实验

在仓库根目录执行，依赖沿用 TREC6.md，分词器使用 tokenizers==0.22.2。新脚本默认串行执行两个数据集各三个方法。先运行两轮，确认完整测试和 final.pt 重载，再执行长跑。

```bash
OUTPUT_ROOT=outputs/pilot bash algorithms/run_recheck.sh --T 2
for d in outputs/pilot/{trec6,subj}/*_recheck; do
  python algorithms/recheck_eval.py "$d" || exit 1
done
bash algorithms/run_recheck.sh
```

可设环境变量 `DATASETS=trec6` 或 `METHODS="ub_smoe fedemoe"`。用 `--dataset_root` 指定缓存目录。新入口 T=500 严格执行 500 次更新，索引为 0 到 499，初始评估另存。旧入口为 0 到 500，和旧归档作图应只取前 500 次更新，先对齐原始轮号。比较前检查 partition_summary.json、config_used.yaml 及 summary.json 内的初始化摘要。结果目录自动避开重名。final.pt 用于推理，不含完整训练恢复状态。不同设备浮点误差可能导致重载严格检查失败。

## 逐项核对

### Fed-MoE

[作者 SENT140 入口及同目录文件](https://github.com/FancyAI-SCNU/FedMoE_IJCAI_2025/tree/26a979d5751991b6559de09847f48f3233e2a92d/fed_moe_sent140)。核对了 fedmoe.py 的 main、train_clients、server_iteration_training、update_server_experts、fedavg_server_to_client，train.py 的 confidence 和服务器训练，moe_bert.py 的门控和分发，以及 utils.py 的测试。对应本仓库 Sent140 和 fedmoe_sent140.py。

1. 原版多个预训练 BERT 改为同一随机初始 Switch 主干，服务器三个路由专家有独立分类头，外层门控和噪声网络使用 Switch。客户端从上次下发状态开始，首次参与使用共同初始模型。按公共 SGD 和每轮衰减重建本地优化器，不继承原客户端的 0.9 动量。
2. 作者默认服务器训练 500 正例和 500 负例，用 200 条测试标签探测。这里仅从训练分区按类轮转预留 1200 条，保留每人至少 5 条，固定种子随机拆成 1000 条服务器训练和 200 条独立探测。六分类按可用量补齐，各类数不保证完全相同。TREC-6 客户端剩 4252 条，SUBJ 剩 6800 条。原始测试集全部只用于评估。公共数据开销及客户端有效数据量与其他组不同。
3. 真类概率 P 和确定性门控 G 计算 GᵀP，按行 softmax 聚合，移动系数 0.1。服务器 SGD 动量 0.9，恢复作者命令实际的专家 lr=0.0005、门控 lr=0.005，服务器训练 2 个 epoch，使用项目 bs=20。带噪探索、负载、熵和 L2 沿用原移植。训练后重新计算 G，按列 softmax 下发。旧日志把训练后权重记作上行，新版分开记录 routed_weights、post_fit_weights 和 downlink。
4. 上游默认 nme=0，但回传代码访问主专家且写死五人。这里无主专家，覆盖所有本轮参与者。为了降低内存，保存每批不可变专家快照和客户端系数，重返时才计算加权参数；计算顺序可能产生浮点尾差。推理只用服务器门控和专家库。原版评估合并专家概率，默认外层 K=1 时与所选 logits 的 argmax 一致。
5. 作者外层 K=1 对唯一选中值做 softmax，分类梯度对外层门控为零，负载分支仍能训练门控。保留默认行为。`--infer_k 2` 只用于单独的机制消融，改变外层分发和融合，不能混为作者默认结果。

### UB-SMoE

[作者实现](https://github.com/vantuan5644/UB-SMoE/tree/1cadde4e6a57d2490aa522074d215c85e6f5db5c/ub_smoe)。从 scripts/run_ubsmoe_commonsense.sh、cli.py 到 federated.py、model.py、trainer.py、aggregator.py、eval.py。对应 Balanced 和 switch_comparisons.UBSMoE。

1. 原版异构 K、预训练 OLMoE、LoRA 合并和生成评测换成统一 Top-1、全参数 Switch 和文本分类。每个客户端复制当前全局模型。保留项目原始门控概率和均衡损失。原 preserve_top_n=2 在 K=1 时完全旁路偏置。默认改为 0 使 DMR 有效，`--preserve_top_n 2` 可检查作者原值。
2. 按层号加 42 初始化 phi。旧版只有服务端偏置更新。新版还在本地用独立 AdamW 优化 phi，lr=0.001、eps=0.01、无衰减，梯度与模型一起裁剪到 1。公共模型继续使用 base.py 的 SGD。未移植大模型的微批累积和预热。本地 phi 只影响本轮路由，服务器根据利用率和上一轮全局 phi 更新。
3. 按客户端样本量乘专家利用率对每个专家聚合，零利用率回退样本量权重，其他参数按样本量聚合。上一轮参数差为完全未选中的专家提供伪梯度，按真实梯度范数的 0.1 缩放，公共分母抵消。仅有少量路由仍视为已激活。检查 local_phi_steps 与 pg_parameter_injections，后者为参数张量次数。评估使用全局模型和最新 phi，不能只加载 server。

### FedEMoE

[作者实现](https://github.com/Stephen-Chow1/FedEMoE-CIKM/tree/e2d6bad39b75a39e4e018d943c3470fe5b992091)。核对 main.py、configs/fedemoe.yaml、experiments 下 trainer、client、server、egca，以及 models/emoe.py 和 utils/edl_loss.py。对应 Evidential 和 switch_comparisons.FedEMoE。

1. 按参与顺序分配模型池槽位，初始使用同一模板。使用共享输出的 CE、EDL MSE 和系数 0.1 的 KL，按累计本地 epoch 在 10 个 epoch 内退火，另保留 Switch 负载项。原来的动态 K、证据门控和逐专家分类头与固定 Switch 冲突，不能同时保留。
2. 旧代码把一句话的最终预测复制给所有接触该句的专家。新版在本地训练后重新前向，取每层实际激活的 FFN 输出，按句子、专家分别平均其收到的 token，再通过现有 norm 和 head 计算 Softplus 类别证据。只用于训练集证据统计，不改变测试路径。共享头对中间层输出的投影依然是代理量，不等同于独立监督的分类头。
3. 池大小等于参与数，排除自身选至多四个父模型。基于拼接证据的余弦差异和阈值 0.5 决定融合或重组。融合按专家权重处理 FFN 与路由行，共享分类头按汇总类别证据逐行融合。重组逐层匹配 FFN 并同步复制路由行，主干包含共享头。模型池均值用于测试，下一轮继续下发各槽模型。

## 源码对照测试

将三个 GitHub 仓库按原仓库名放在同一目录并检出上面链接中的 SHA。测试会校验 HEAD。未配置 AUTHOR_ROOT 时，依赖源码的用例会跳过。

```bash
AUTHOR_ROOT=/path/to/checkouts OMP_NUM_THREADS=1 python -m pytest -q \
  tests/test_source_recheck.py tests/test_switch_comparisons.py \
  tests/test_trec_baselines.py tests/test_small8.py
```

测试对相同输入比较作者的门控、稀疏分发、分类梯度、UB 聚合与偏置及伪梯度方向、EDL 损失及梯度、EGCA 路由行与隐藏层融合和重组。另测上下行、池分发、路由偏置恢复、逐专家证据和全局测试。没有对原 BERT、OLMoE 和视觉模型做端到端数值等价声明。
