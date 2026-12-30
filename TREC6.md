# TREC-6 与 SUBJ 对比实验

## 统一运行五个方法

先安装下文列出的基础依赖及 DDOME 依赖。在仓库根目录运行以下命令，按数据集依次执行 10 个独立进程。队列不包含 FedAvg 或 Ours，不读取或覆盖旧结果。单个运行失败后继续其余任务，结束时列出失败任务并返回非零退出码。

```bash
python algorithms/run_comparisons.py --dry-run
python -u algorithms/run_comparisons.py
```

只跑一个数据集或补跑指定算法时可用以下命令。

```bash
python -u algorithms/run_comparisons.py --datasets subj --methods fed_moe fedmoe_da
```

模型、轮次、采样、优化器等公共参数全部由 base.py 的数据集预设解析。两个数据集默认均为 100 抽 10，T=500，对应日志 0 至 500。SUBJ 为 8000 条训练、2000 条测试，使用 SetFit/subj 的 label 字段。若已有完整、校验通过的 Parquet 缓存则复用，否则下载 JSONL。DDOME 需要联网加载冻结编码器或指定本地 `--encoder`。输出在 `outputs/comparisons/<dataset>/<method>/`，重名自动加后缀。

默认队列采用以下 V2 专属设置。加 `--preset original` 可复用原有专属默认值。直接调用 trec_baselines.py 同样保留原参数，支持 `--dataset subj`。所有改动均为待实测设置。不要依据测试集排名挑选版本。归档 FedAvg 若使用不同训练配置，应单独说明。

| 方法 | V2 专属设置 | 每轮 summary.json 的 aggregation_info |
|---|---|---|
| FedMoE-DA | P=3，温度 0.5，refresh=1 使用本轮路由代理 | 各层跨编号权重、自身权重与熵 |
| FedVLA-EDA | 保持原算法 | 每层按 selected_clients 顺序的权重 |
| Fed-MoE | 内循环 10 步，门控学习率 0.001，仍从训练划分中预留 128 条 | α、末批客户端权重熵及门控熵 |
| DDOME | 外层选 3 个，每轮抽取 3 个锚客户端 | 外层各模型被选择次数 |
| SOMFed 适配版 | TREC-6 聚 6 类，SUBJ 聚 2 类，256 条无标签训练样本，阈值仍为 0.6 | 非对角余弦范围、均值、通过比例、簇大小和各候选分配量 |

Fed-MoE 的客户端训练样本总数为 TREC-6 5324、SUBJ 7872。DDOME 的锚采样会改变入选客户端。不同方法的整模型数量、测试时集成和预训练资源也有差异。以下为原版单独入口的默认值和方法细节。

## 单独运行与原始设置

在仓库根目录执行。先按 README 安装匹配的 PyTorch 与 torchvision 以及基础依赖。DDOME 额外需要 transformers 和 safetensors。

```bash
python -m pip install transformers==4.57.3 tokenizers==0.22.2 safetensors
python -u algorithms/trec_baselines.py --method ddome
python -u algorithms/trec_baselines.py --method fed_moe
python -u algorithms/trec_baselines.py --method fedmoe_da
python -u algorithms/trec_baselines.py --method fedvla_eda
python -u algorithms/trec_baselines.py --method somfed_adapted
```

默认使用 base.py 的 trec6 预设。100 客户端，每轮抽 10 个，Dirichlet α=0.1，每人至少 5 条，seed 77，E=1，bs=20，AdamW，lr=0.0003，weight_decay=0.01，指数衰减 0.999。模型为随机初始化的 SwitchSmall8，6 层，dim=128，第 2、4、6 层各 8 个内部专家，Top-1，aux=0.01，序列长度上限 64。所有方法沿用仓库的 **0 到 T 闭区间**，默认 T=500 实际更新 501 次。严格 500 次需所有方法都传 `--T 499`。如使用 motivation.py 的 hml 配置，所有命令追加 `--m 200 --frac 20`。只做两轮检查可追加 `--T 1`。

使用 [SetFit/TREC-QC](https://huggingface.co/datasets/SetFit/TREC-QC) 的 label_coarse，训练 5452，测试 500。已有成对且哈希匹配的旧 Parquet 缓存优先。新下载改用 JSONL。比较时请核对所有运行的 dataset_source、类别计数和 partition_summary.json，避免混用缓存。支持 `--dataset_root`。输出在 outputs 下，含 config_used.yaml、partition_summary.json、results.csv、summary.json 和 final.pt。final.pt 仅保存最终模型及预测所需状态，不能用于完整断点续训。整模型方法和私有参数在 CPU 按客户端缓存，100 客户端时每套完整 Switch 权重约占 3 GB，总内存和磁盘需留余量。避免同时启动多组。

## 论文映射及不可直接比较之处

- [DDOME，NeurIPS 2025，算法 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/03bb44eceb94537ee2e2f00a8dca60b1-Paper-Conference.pdf)。默认外层 5 个独立 Switch，普通客户端按全量本地特征的累计分数选 2 个，联合训练两层排序网络和选中模型。按类别比例最远优先选 5 个锚客户端，每轮优先抽 2 个，固定一对一专家并单独监督排序器。仅对选择对应专家的客户端等权平均，排序器全参与者等权平均。冻结 TinyBERT 只提取特征，默认从 kallidavidson/TinyBERT_General_4L_312D 加载固定版本，也可用 `--encoder /path/to/bert` 指向兼容 BERT uncased 词表的本地 safetensors 目录。原文文本专家用预训练初始化，这里专家沿用项目从头训练。官方测试集整体视为一个未见客户端，先用无标签输入选子集，再逐样本选一个模型，因此存在测试输入间依赖。
- [Fed-MoE，IJCAI 2025，算法 1、式 3–13](https://www.ijcai.org/proceedings/2025/0610.pdf)。每个客户端一个完整 Switch。服务器有主模型、3 个完整路由模型和独立 Switch 门控。按参与者真类概率与门控输出计算相关矩阵，行归一化更新专家，交叉熵与 0.001 倍门控熵更新门控及 α，再按列归一化回传完整模型。默认从训练划分中不重复抽出 128 条带标签样本，保留每人最低数量，客户端合计 5324 条。索引存于 public_indices。每轮 3 个公共批次，最后一批重算回传权重，移动系数 0.5，推理取 2 个路由模型。可调整 public_size、inner_steps、moving、infer_k。这些是 TREC 适配值。
- [FedMoE-DA，式 5、8–11](https://arxiv.org/abs/2411.02115)。共享主干等权平均，路由器和分类头私有，逐层汇集参与客户端所有编号的专家，以路由权重行计算余弦，保留自身及前 P 名（含边界并列）并按温度归一化。P=5、I=5、温度 1。为适应部分参与，按客户端 ID 和层保存历史代理，首次参与用当前值，每 5 轮在聚合后刷新参与者代理。候选限当轮，单机模拟 P2P。
- [FedVLA-EDA，式 7–9、算法 2](https://arxiv.org/abs/2508.02190)。只迁移 EDA。输入嵌入、投影与分类头本地保留。每个稀疏块按激活次数向量的余弦矩阵行和归一化，权重作用于整个块，包括注意力、路由及专家。无路由统计的稠密块、相对位置偏置和最终归一化等权平均。保留项目 Top-1，不包含机器人双门控和动作模块。
- [SOMFed，FGCS 2025](https://doi.org/10.1016/j.future.2025.107798)。**仅为探索性适配 somfed_adapted，不能作为原版复现报告。** 出版页可核实 DE、MC、MASS、余弦阈值 0.6、按预任务准确率差距做贝叶斯优化及动态样本选择。未取得 CLA 公式与全部异步规则。本实现同步模拟活跃节点，按整模型余弦阈值筛选后等权平均，供各节点下次训练。共同初始化可能使候选全部过阈值。评估用户在聚合前的本轮模型中选专家，使用 128 条去标签训练输入做集中校准，随机词向量求和后聚为 4 类。冻结各模型表示，用原序与逆序判别代替图像预任务，以高斯过程搜索岭回归强度与训练样本比例，最大化前两名准确率差。动态样本比例仅近似 CLA。按簇选择专家后拟合线性门控。少于 4 条的簇回退首个候选。没有复现异步延迟和掉队节点。

FedMoE-DA 和 FedVLA-EDA 的官方测试指标是本轮参与者的预测概率均值，不下发私有参数均值，也不等于个性化客户端准确率。多模型评估、预训练编码器、公共数据和锚采样会改变预算或数据条件。论文需分列说明。原项目的 server_lr 和 shared_server_lr 不控制这些基线。

离线检查可执行 `python -m pytest -q tests/test_trec_baselines.py`。
