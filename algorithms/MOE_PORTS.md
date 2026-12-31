# 五种联邦 MoE 方法的 Switch 适配 V2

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

结果在 outputs/数据集/expert_方法_版本_v2/，已有目录沿用项目自动编号。原算法仍使用 algorithms/expert_semantic_bias.py。不要在 YAML 或命令行里为不同方法指定同一个 run_name。查看 config_used.yaml 确认最终配置，并比较 summary.json 的 partition_sha256 和 selected_clients。

## 聚合对照

两个字母依次表示共享参数、专家参数。s 表示在当轮参与者中按训练样本数归一化，u 表示等权。ss 对应 FedAvg，uu 是纯等权平均，su 和 us 分别只对共享参数或专家参数使用样本量权重。所有对照沿用同一训练入口、初始化和测试集。只使用原有结果字段。

```bash
for mode in ss uu su us; do
  python -u algorithms/moe_ports.py control "$mode" --dataset trec6 --output_dir outputs/trec6
done
```

## 公共配置

公共默认值为 seed=77、T=500、m=200、frac=20（绝对人数）、E=1、bs=20、SGD、lr=0.005、lr_decay=0.999、lr_schedule=exp、partition=dir、dir_alpha=0.1、balance=False、min_samples=5。两种服务器步长都是 1.0。第 0 轮只评估初始化，训练轮次为 1 至 T。旧版从 0 到 T 共训练 T+1 次，旧日志不能直接按轮号对齐。公共设置变更会影响其他使用 base.py 默认值的入口，显式 YAML 和命令行覆盖仍生效。

dim=128、embedding_dim=128、depth=6、num_heads=4、mlp_ratio=4、num_experts=8、top_k=1、moe_layers=[1,3,5]、max_length=64、aux_loss_coef=0.01。文本长度和词嵌入宽度只用于文本模型。图像和文本均计算辅助负载损失。V2 的普通共享参数按本轮参与客户端的样本数加权。原算法 expert_semantic_bias.py 保持原有等权及历史动量逻辑。V1 代码见提交 e691642，V2 使用新目录名。

## 实现范围和可选参数

两版都是 Switch 适配，保留每层 8 个专家、Top-1。mechanism 保留基础模型的参数结构。architecture 加入各方法的特定组件。UB-SMoE、FedTAR、FedWeave 架构版使用秩为 8 的低秩分支（--port_rank），与随机初始化的专家基础投影联合训练。FedTAR 的低秩 A 矩阵固定。各项默认值为本项目适配设置，未经真实数据调优。

| 方法和参考源码 | V2 行为 | 可选参数及默认值 |
|---|---|---|
| [CIKM FedEMoE](https://github.com/Stephen-Chow1/FedEMoE-CIKM/blob/HEAD/experiments/egca.py) | 路由概率使用归一化 Dirichlet 参数。机制版对被选专家输出使用停止梯度的共享分类头，架构版使用独立证据头和最多 4 组专家池。两版都按真类证据融合，固定 Top-1，未使用动态 K | --evidence_loss 0.1，架构版 --diversity_threshold 0.5 |
| [UB-SMoE](https://github.com/vantuan5644/UB-SMoE/tree/HEAD/ub_smoe) | 使用样本数与专家利用率加权，训练及推理时使用相同的调制路由。空闲专家注入伪梯度。所有客户端共用 K，异构缩放为 1 | --ub_momentum 0.5，--ub_pseudo 1 |
| [IJCAI Fed-MoE](https://github.com/FancyAI-SCNU/FedMoE_IJCAI_2025/tree/HEAD/fed_moe_cifar10) | 按客户端已见类别平均真类置信度与门控匹配分数。服务器将反向匹配汇总为类别软目标，下一轮由客户端训练路由器。架构版每层共享一个本地 FFN，保留固定分支及专家回传。不使用公共服务器训练集 | --match_temperature 0.1，--gate_loss 0.1 |
| [FedTAR](https://github.com/Tingqi0708/FedTAR/tree/HEAD/fedtar) | 使用相同的固定随机隐藏向量探测上传的路由器，结合本地激活与前两名共现。按层、按专家分别进行 PCA、聚类及岭回归投影。与原算法的公共任务锚点和整体更新投影有差异。无特征差异时退回样本加权 | --tar_beta 0.5，--tar_dim 8，--tar_ridge 0.0001 |
| [FedWeave](https://github.com/SowingG2333/FedWeave/tree/HEAD/src) | 以在线词元原型代替离线样本聚类。原型给出路由监督目标，取消训练时强制改派，按实际分发量聚合专家。架构版加入余弦原型路由项 | --weave_ce 0.1，--weave_momentum 0.5 |

## 验证

```bash
python algorithms/check_moe_ports.py
```

使用非等量客户端合成数据检查四种聚合权重、六个数据集默认值、EGCA 融合和 FedTAR 投影计算，运行两个模态的两轮 CPU 训练与服务器评估。实际精度需在正式数据上验证。调参时使用训练集内单独留出的验证数据，避免根据测试集峰值筛选配置。
