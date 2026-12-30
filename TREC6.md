# TREC-6 与 SUBJ 的联邦 MoE 对比方法

## 运行

在仓库根目录按 README 安装基础依赖及匹配的 PyTorch、torchvision。DDOME 额外使用冻结的 BERT 编码器。

```bash
python -m pip install transformers==4.57.3 tokenizers==0.22.2 safetensors
python algorithms/run_comparisons.py --dry-run
python -u algorithms/run_comparisons.py --methods fed_moe fedvla_eda
python -u algorithms/run_comparisons.py --methods ddome fedmoe_da somfed_adapted
```

不加 `--methods` 时运行两个数据集各五组，不含 FedAvg 和 Ours。可用 `--datasets trec6` 或 `--datasets subj` 限制数据集。支持 `--dataset_root` 和本地 `--encoder` 路径。各任务串行运行，失败后继续并在最后报告。默认输出到 `outputs/source_comparisons/<dataset>/<method>/`，重名自动加后缀。每组包含 config_used.yaml、partition_summary.json、results.csv、summary.json 和 final.pt，权重文件用于最终评估，不能完整断点续训。整模型方法可能需要数 GB 主机内存与磁盘空间。

默认预设为 `source`。旧参数选项 `--preset v2` 和 `--preset original` 仅影响专属参数，仍调用新版算法。复现历史实现请使用提交 `785cc12`。尤其注意旧 v2 会把 Fed-MoE 服务器内循环设为 10 次，成本显著增加。

## 公共设置

启动器不覆盖 base.py 的模型、划分、客户端优化器和训练参数。当前两套文本预设均为 SwitchSmall8，随机初始化，dim=128，6 层，第 2、4、6 层各 8 个内部专家，Top-1，aux=0.01，最大长度 64。200 个客户端，每轮 20 个，Dirichlet α=0.1，每人至少 5 条，seed=77，E=1，bs=20，SGD，lr=0.005，weight_decay=0，lr_decay=0.999。原循环包含 0 和 T，T=500 共更新 501 次。单独入口支持 base.py 原有命令行参数。

TREC-6 用 SetFit/TREC-QC 的 label_coarse，5452/500。SUBJ 用 SetFit/subj 的 label，8000/2000。两者优先使用完整、通过哈希检查的旧 Parquet 缓存，否则下载 JSONL。比较时核对 dataset_source、partition_summary.json、样本量及实际优化器。训练预算有下述区别，尤其是公共数据、外层整模型数量、锚采样、预训练编码器和测试时集成。

## 两个源码移植

### Fed-MoE

依据 [作者 SENT140 目录](https://github.com/FancyAI-SCNU/FedMoE_IJCAI_2025/tree/26a979d5751991b6559de09847f48f3233e2a92d/fed_moe_sent140) 中 fedmoe.py、train.py、moe_bert.py、utils.py，实现在 algorithms/fedmoe_sent140.py。[IJCAI 论文](https://www.ijcai.org/proceedings/2025/0610.pdf)与代码有差异，默认采用文本脚本的可运行适配。

- 每个客户端仍是完整 Switch。服务器用 3 个完整路由专家、外层门控及固定参数的噪声网络。外层每样本选 1 个专家，独立于内部 token 路由。文本脚本默认 nme=0，沿用这一选项。可加 `--main_expert 1` 启用主专家和可学习 α。
- 只从客户端训练划分中预留 128 条样本，尽量按类别均衡并保持每人至少 5 条。索引和计数写入 public_indices、public_counts。TREC-6 客户端共 5324 条，SUBJ 共 7872 条。上游相关性探测使用 Xtest 的子集，这里探测与服务器训练共用预留训练样本，不使用测试标签。
- 在全部预留样本上按固定顺序收集真类置信度 P 和确定性稀疏门控 G。按 GᵀP 的行 softmax 更新路由专家，移动系数 0.1。可选主专家用参与者等权平均。训练后重新探测整个预留集，按列 softmax 回传。开启主专家时再拼入 1−α 并做第二次列 softmax。按源码直接覆盖所选客户端，不追加论文式 13 的本地残差。
- 每轮默认 1 次服务器迭代，每次 2 个服务器 epoch。使用 SGD 动量 0.9，专家学习率取公共初始 lr，门控为其 10 倍，可选 α 为 1e-5。使用带噪 Top-k 和逐批探索，损失包含分类、负载变异系数、类别熵和 L2。上游 K=1 时硬选中的权重恒为 1，门控学习主要依赖预计负载损失。服务器专属优化器不改变客户端公共优化器。
- 上游文本入口默认关闭主专家，但回传函数仍访问主专家且固定遍历 5 人。此处关闭时仅同步路由专家，开启时按实际人数等权更新主专家，回传覆盖所有参与者。支持动态文本长度和空路由，不使用固定 64 的形状判断。保留共同初始化，替换上游 BERT 为本项目 Switch。summary.json 记录双向权重、公共样本数、探索率及末批服务器损失。

### FedVLA-EDA

依据 [civilizaa/FedVLA 的第三方 NumPy 实现](https://github.com/civilizaa/FedVLA/blob/c1245e7a6cdf8649591dd9145a40bf694e4c0bd8/fedvla_scaffold/fl_core.py) 和 [论文式 7–9](https://arxiv.org/abs/2508.02190)。只移植 EDA，保留本项目 Switch 路由，不启用机器人双门控或动作模块。trec_baselines.py 中 eda_weights 接收客户端×稀疏层×专家的计数，双精度计算每层余弦矩阵及归一化行和，aggregate_trunk 用模型精度做加权收缩。相应块的注意力、归一化、路由和专家共享该层权重。无计数的稠密块、相对位置偏置和最终归一化等权平均。整层全零时使用均匀权重以避免清零。词嵌入、投影、分类头保留在本地。日志 layer_weights 的列顺序与 selected_clients 相同。

## 其余三项公式核对

- [DDOME，算法 1 和第 4 节](https://proceedings.neurips.cc/paper_files/paper/2025/file/03bb44eceb94537ee2e2f00a8dca60b1-Paper-Conference.pdf)。ranked_subset 对每个样本先 softmax，再累计选 Top-K。普通客户端按完整分布中相应权重加权专家输出，不在子集内重归一化。锚客户端分别对任务和固定专家编号使用交叉熵。排序器在参与者间等权平均，专家仅对选中者平均。测试先对无标签测试输入整体选子集，再逐样本选最高分专家。差异在于采用本项目随机初始化 Switch 而非预训练文本专家，保留内部负载损失。冻结 TinyBERT 提取特征。按类别比例最远优先选 5 个锚客户端，默认每轮抽 2 个锚，普通客户端选 2 个外层专家。官方测试集视为一个未见客户端。
- [FedMoE-DA，算法 1 和式 5、8–11](https://arxiv.org/abs/2411.02115)。主干等权平均，层内跨编号路由行余弦，按第 P+1 大值设阈值，含自身与边界并列，温度 softmax 后同步混合专家。默认 P=5、τ=1、I=5。原文全参与并使用历史矩阵。部分参与下只用本轮候选，按客户端与层保存代理，首次参与用当轮代理，定期在聚合后刷新，可能超过 5 轮未刷新。日志记录 max_proxy_age。显式 refresh=1 时使用当轮代理。路由与分类头本地保存。单机模拟 P2P。
- [SOMFed，出版页](https://doi.org/10.1016/j.future.2025.107798)。公开方法说明支持按整模型余弦选择同伴、聚类、选择代理任务准确率最高的专家、按准确率差距做贝叶斯优化及动态样本选择。无法逐式核实 CLA 和完整异步协议。保留 somfed_adapted 名称。当前同步模拟，阈值 0.6，使用聚合前候选模型和 256 条无标签训练输入，TREC-6 聚 6 类，SUBJ 聚 2 类。使用随机词向量、原序/逆序判别、岭回归探针和高斯过程选样本比例与正则系数。少于 4 条的簇改用全体校准样本的代理任务选专家，避免按客户端顺序选择。此回退为工程处理。不能作为原版 CLA 的严格复现。

FedMoE-DA 与 FedVLA-EDA 在统一测试集上平均当轮参与者的预测概率。这是全局集成评估，与原生个性化指标不同。对所有方法均不以测试准确率决定训练参数。

## 检查

```bash
python -m pytest -q tests/test_trec_baselines.py tests/test_language_tasks.py tests/test_algorithm_config.py
```

## 新增的两个联邦 MoE 对照

只跑新增两组时，在仓库根目录执行以下命令。默认依次跑 TREC-6、SUBJ，只跑一个数据集时追加 `--datasets trec6` 或 `--datasets subj`。不指定方法时保持原有五组队列。

```bash
python -u algorithms/run_comparisons.py --methods ub_smoe_adapted fedemoe_adapted
```

两组都用原有客户端划分和随机采样，不需要公共样本、预训练权重或额外分类头。模型均为完整的 SwitchSmall8，评估单个全局模型。报告实验时请保留 adapted 标记，说明以下适配。实现见 [switch_comparisons.py](algorithms/switch_comparisons.py)。

### UB-SMoE adapted

参考 [作者仓库](https://github.com/vantuan5644/UB-SMoE/tree/release/ub_smoe) 的 model、trainer、aggregator。原版异构 Top-K 和 LoRA 改为全客户端 Top-1 与完整参数训练。保留候选数从 2 调为 0，避免锁定唯一候选。每层按样本权重与专家利用率乘积归一化聚合专家；未收到路由时回退到样本加权。其他参数按样本量加权。服务器路由偏置使用 0.5 动量，训练和评估都使用偏置。

从第二轮开始，用上一轮全局专家变化的反方向给当前批次未激活的专家补梯度。各客户端 K 一致，缩放因子为 1。按原实现将补偿梯度总范数缩放到真实梯度范数的 0.1 倍，统一步长因子在归一化中抵消。可通过单独入口的 `--pg_scale` 修改。查看 summary.json 中的 phi 和 pg_parameter_injections（参数张量次数）。恢复评估时构造一次 UBSMoE 实例并调用其 load_checkpoint 载入整个 final.pt，单独加载 server 不包含路由偏置。

### FedEMoE adapted

参考 [CIKM 作者仓库](https://github.com/Stephen-Chow1/FedEMoE-CIKM) 的 experiments/client.py、egca.py、server.py 和 utils/edl_loss.py。保留 Switch Top-1，省去原版动态 K 和独立专家分类头。共享分类 logits 用于 CE、EDL 均方误差和退火 KL。训练后对本地训练集额外做一次无梯度前向。每句对每层实际选到的各专家各贡献一次共享分类头的 Softplus 证据，同句多次选中不重复计数。这个代理量无法区分同一句中不同专家各自的分类置信度。

模型池大小为当轮参与数，按参与顺序下发。每个槽从其他槽抽至多四个父模型。根据全池证据余弦差异切换融合与重组（默认 `--egca_tau 0.5`）。融合按类别证据归一化后对活跃类取均值，应用于 FFN 和对应路由行，共享分类头按跨层汇总的类别证据逐行融合。重组按证据选主干，逐层贪心匹配专家及其路由行。池均值用于全局评估，下一轮继续下发池内模型。查看 summary.json 中的 fusion_probability、fused 和 pool_size。final.pt 包含整个池，磁盘和显存需求较高。
