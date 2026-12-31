# 五种联邦 MoE 方法的 Switch 适配

在仓库根目录运行。使用项目已有环境和数据，支持单标签分类。两个版本均在服务器上用同一个全局模型评估 server_test。训练过程中不读取测试数据做聚合、原型发现或门控训练。

```bash
python algorithms/moe_ports.py fedemoe mechanism --dataset subj --output_dir outputs/subj
python algorithms/moe_ports.py fedemoe architecture --dataset subj --output_dir outputs/subj
```

在一个数据集上依次运行全部十组，可替换为 trec6、agnews、cifar10、cifar100 或 cinic10。

```bash
set -e
dataset=subj
for method in fedemoe ub_smoe fed_moe fedtar fedweave; do
  for variant in mechanism architecture; do
    python -u algorithms/moe_ports.py "$method" "$variant" --dataset "$dataset" --output_dir "outputs/$dataset"
  done
done
```

结果在 outputs/数据集/expert_方法_版本/，已有目录沿用项目自动编号。原算法仍使用 algorithms/expert_semantic_bias.py。不要在 YAML 或命令行里为不同方法指定同一个 run_name。查看 config_used.yaml 确认最终配置，并比较 summary.json 的 partition_sha256 和 selected_clients。

## 公共配置

公共默认值为 seed=77、T=500、m=200、frac=20（绝对人数）、E=1、bs=20、SGD、lr=0.005、lr_decay=0.999、lr_schedule=exp、partition=dir、dir_alpha=0.1、balance=False、min_samples=5。两种服务器步长都是 1.0。第 0 轮只评估初始化，训练轮次为 1 至 T。旧版从 0 到 T 共训练 T+1 次，旧日志不能直接按轮号对齐。公共设置变更会影响其他使用 base.py 默认值的入口，显式 YAML 和命令行覆盖仍生效。

dim=128、embedding_dim=128、depth=6、num_heads=4、mlp_ratio=4、num_experts=8、top_k=1、moe_layers=[1,3,5]、max_length=64、aux_loss_coef=0.01。文本长度和词嵌入宽度只用于文本模型。图像和文本均计算辅助负载损失。常规共享参数按参与客户端等权聚合，FedWeave 的路由器另按样本数聚合。方法特有的统计和权重由各自实现计算，不通过 CRAFT 的 expert_rho_mode 切换。

## 与源码的对应关系及限制

论文中应标为适配版。mechanism 保持原模型参数结构，允许改变本地损失、路由行为和服务器聚合。architecture 在同一主干内调整模块。两者均保留 8 个服务器专家和 Top-1，未复用外部预训练权重。对采用低秩投影的架构版，默认 --port_rank 8，冻结专家原线性层，保留共享主干训练。此设置与原生大模型微调的训练参数比例不同。

| 方法与源码 | mechanism | architecture 额外改动 |
|---|---|---|
| [CIKM FedEMoE](https://github.com/Stephen-Chow1/FedEMoE-CIKM/blob/HEAD/experiments/egca.py) | 用路由到专家的样本真类置信度近似证据，按类别跨客户端归一化，再平均活跃类别权重 | 每个专家增加证据头和 Dirichlet 期望交叉熵，系数 0.1。最多 4 组专家池按余弦多样性选择加权融合或重组，池均值用于测试。只保留专家池，未引入动态 K |
| [UB-SMoE](https://github.com/vantuan5644/UB-SMoE/tree/HEAD/ub_smoe) | 按样本数与利用率除以 K 的乘积聚合，未使用时退回样本权重。本地路由使用利用率反馈，动量 0.5。空闲专家在优化器更新前注入上一轮伪梯度，Gamma=1 | 低秩专家，服务器也保留 phi 调制。所有客户端的 K 相同，伪梯度缩放为 1。Top-1 下不锁定首选专家 |
| [IJCAI Fed-MoE](https://github.com/FancyAI-SCNU/FedMoE_IJCAI_2025/tree/HEAD/fed_moe_cifar10) | 无公共探针集。按类别汇总客户端真类置信度和服务器门控在本地特征上的概率，矩阵相乘并按客户端 softmax，聚合同编号专家 | 每层客户端路由槽共享单个可训练 FFN，按反向相关性回传专家组合。额外固定分支从首轮客户端均值初始化后冻结，学习混合系数。未使用原版服务器预训练数据 |
| [FedTAR](https://github.com/Tingqi0708/FedTAR/tree/HEAD/fedtar) | 本地训练期间收集概率均值和前两名共现，仅实际执行 Top-1。PCA 至多 8 维，至多 3 簇，簇内外加权、岭回归和投影，正则 1e-4，与样本加权增量各占一半。使用专家增量 Gram 矩阵计算 | 专家低秩适配，固定 A，仅投影 B 更新。两版都用本地训练流代替公共锚点 |
| [FedWeave](https://github.com/SowingG2333/FedWeave/tree/HEAD/src) | 以路由权重初始化在线原型，按词元余弦相似度分桶，约束训练时 Top-1，路由交叉熵系数 0.1。各专家按桶量、路由器按样本数分别聚合 | 增加低秩专家和带余弦原型项的路由器。以层内词元桶代替原始离线样本原型发现和分桶独立优化 |

## 验证

```bash
python algorithms/check_moe_ports.py
```

CPU 合成数据检查覆盖 10 个适配版本和原算法的图像、文本训练，检查六个数据集默认值、EGCA 权重、FedTAR 投影等价性、两轮训练和服务器结果。完整数据集的精度、显存、耗时及与原论文的数值一致性需要另行实验。
