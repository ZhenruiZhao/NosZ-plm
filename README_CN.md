# NosZ PLM：用于 NosZ 筛选的蛋白语言模型

[English](README.md)

NosZ PLM 面向基因组和宏基因组蛋白 FASTA，筛选可能编码氧化亚氮还原酶（NosZ）的候选序列。工具结合冻结的 **ESMC-600M** 编码器、线性 SVM 与 sigmoid 校准器，支持高通量初筛和候选排序。预测用于确定候选优先级；功能确认需要结合保守位点及生物学上下文证据。

## 1. 为什么需要蛋白语言模型筛选 NosZ？

BLAST、DIAMOND、MMseqs2 和 HMMER 等常规方法适合寻找相关序列，但面对高度分化的蛋白和低相似度“暮光区”命中时，结果可能难以判断。放宽显著性或相似度阈值可能找回候选，也可能引入无关蛋白；不同工具使用的比对或序列轮廓模型与评分规则并不相同。

| 方面 | 序列或轮廓搜索 | NosZ PLM |
| --- | --- | --- |
| 使用的证据 | 与参考序列或轮廓的相似性 | 蛋白语言模型表征和训练得到的线性分类器 |
| 分化较大的候选 | 弱匹配可能难以判读 | 提供补充评分供进一步核查，不保证对任意数据都有足够灵敏度 |
| 结构信息 | 可在后续单独考虑 | 序列表征可能包含结构相关信号；分类器没有接收结构输入 |
| 工作流 | 参考搜索或宽松预筛 | 冻结编码器，无需微调；可筛选输入 FASTA 或辅助预筛后的排序 |

我们的研究目标是探索模型学到的、可能包含进化和结构相关信号的蛋白表征能否补充现有注释，帮助提高 NosZ 识别准确性。当前版本**不将三维结构或结构比对结果作为模型输入**。SVM 与原型离群标记用于候选排序和复核；它们尚未被证实相对于强基线提高远源检出率或降低假阳性。[蛋白语言模型与远源同源识别研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC11344590/)可作为背景阅读。

## 2. 环境与安装

- 需要 Python 3.13 和支持 CUDA 的 NVIDIA GPU；编码器需要数 GB 显存，长序列可能需要更多。
- 按 [PyTorch 官方说明](https://pytorch.org/get-started/locally/)安装适合本机 CUDA 的 PyTorch 2.11.0，再安装固定版本依赖：

```bash
python -m pip install -r requirements.txt
```

也可运行 `conda env create -f environment.yml`，并确认 PyTorch 支持 GPU。首次使用时，固定版本的 [biohub/ESMC-600M](https://huggingface.co/biohub/ESMC-600M) 会下载到 Hugging Face 缓存，需要网络并遵守模型条款；仓库不包含底座权重。生产实现使用 **Transformers**，不使用独立的 `esm` API。

## 3. 快速开始与运行

```bash
python predict_nosz.py --input examples/sample_input.faa --output predictions.tsv --prototype-similarities
```

- `--input` 和 `--output` 为必填，且必须是不同文件；`--prototype-similarities` 增加三列原型余弦相似度。
- `--batch-tokens 512` 可减小批次；`--encoder-dir PATH` 可指定**相同固定版本**编码器的本地副本。单条长序列仍可能超出显存。
- FASTA 标题中第一个空白字符之前的内容为序列 ID，必须唯一。去除一个末尾 `*`；B/J/O/U 映射为 X，保留 Z。空序列或含不支持字符的序列标为无效。
- 超过 1,800 个氨基酸的序列按不重叠窗口编码，再按残基数加权平均。长度不在 200–1,199 个氨基酸范围内会标记为超出训练长度范围。

## 4. 如何解读结果并判定 NosZ 候选？

### 输出字段与判定阈值

| 字段 | 含义 |
| --- | --- |
| `seq_id`、`length` | FASTA ID，以及去除末尾终止符后的长度。 |
| `raw_score` | 线性 SVM 判别分数，可用于排序；程序**没有**独立配置 raw-score 截断值。 |
| `calibrated_prob` | 基于抽样注释代理标签校准的 sigmoid 分数，并非生化活性概率。 |
| `tier` | 根据 `calibrated_prob` 使用下表的精确规则分层。 |
| `flags` | 以下列出的输入处理与适用范围标记，多个标记以分号分隔。 |
| `novelty_review` | 几何离群复核标记，**不是**新分支判定或独立分类器。 |
| `cladeI_cos`、`cladeII_cos`、`cladeIII_cos` | 可选列，分别为与 `cladeI`、`cladeII`、`cladeIII` 阳性参考原型的余弦相似度。每个原型是先归一化参考表征、求均值后再归一化得到；最大余弦值不能直接指定分支。 |

| `tier` | 对 `calibrated_prob` 的精确规则 |
| --- | --- |
| `high_score` | `>= 0.4430408410069678` |
| `exploratory` | `>= 0.0003656675160107154` 且 `< 0.4430408410069678` |
| `low_score` | `< 0.0003656675160107154` |
| `invalid` | 空序列或包含不支持的字符；分数列为空。 |

`novelty_review = 1` **仅在同时满足** `tier = high_score` 且三个原型余弦相似度的最大值严格 `< 0.9656257629394531` 时触发；否则为 0，包含无效记录，因此无效记录的 0 不表示已经评估。`flags` 所有可能的标记为 `terminal_stop_removed`、`ambiguous_BJOU_to_X`、`outside_training_length_range`、`windowed_embedding`；空值表示没有触发标记。

### 实际示例输出

下表原值来自 [examples/sample_output.tsv](examples/sample_output.tsv)，`—` 代表 `flags` 空值。序列为 UniProt 公开条目 [P19573](https://www.uniprot.org/uniprotkb/P19573/entry)、[Q51705](https://www.uniprot.org/uniprotkb/Q51705/entry)，以及非 NosZ 对照 [P69905](https://www.uniprot.org/uniprotkb/P69905/entry)。

| seq_id | length | raw_score | calibrated_prob | tier | flags | novelty_review | cladeI_cos | cladeII_cos | cladeIII_cos |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: |
| sp&#124;P19573&#124;NOSZ_STUST | 638 | 2.6722906715210017 | 0.9999999999589992 | high_score | — | 0 | 0.9970289721014824 | 0.9862380113141166 | 0.9319954166221585 |
| sp&#124;Q51705&#124;NOSZ_PARDE | 652 | 2.267087181741967 | 0.9999999983117218 | high_score | — | 0 | 0.9976262939457312 | 0.9867588660758989 | 0.941174166430362 |
| sp&#124;P69905&#124;HBA_HUMAN | 142 | -1.773160070843776 | 4.709742904971622e-08 | low_score | outside_training_length_range | 0 | 0.6267665592167608 | 0.6185077433914725 | 0.4423363248046125 |

两条 NosZ 参考序列的模型分数和原型相似度均高于此对照；该对照的长度也超出训练范围。此表用于展示读表方法，不能作为准确率评估。

### 两步法复核

**第一步：排序与分层初筛。** 优先核查 `high_score`。若 `novelty_review = 1`，说明该序列在几何空间中远离三个原型，值得进一步复核，但不能据此认定为远源 NosZ 或新分支。`exploratory` 可根据研究需要及可获得的基因组上下文等证据保留跟进。`low_score` 未达到筛选阈值，但不能证明不是 NosZ；`invalid` 需要修正输入后重跑。有标记时应考虑片段、截短或结构域融合对分数的影响。

**第二步：核查独立生物学证据。**

- **铜结合位点：** 对经典全长 NosZ，核查 CuZ 域的七个组氨酸配体，以及 CuA 域保守的半胱氨酸、组氨酸和甲硫氨酸等配体。`CxxxC`、`HxxxM` 等模式仅供提示，并非普适或充分判据；应与可靠参考序列比对并检查残基位置。若缺少一侧位点，应检查序列完整性和基因组上下文，不能直接推定功能或直接排除。参见[功能组装研究](https://pmc.ncbi.nlm.nih.gov/articles/PMC6601269/)。
- **排查其他注释：** 结合完整序列、结构域和位点，排查 YncE、MTO/SBP56、CoxB/cupredoxin、多铜氧化酶及其他铜蛋白或 β-螺旋桨蛋白。共享折叠或基序不足以确定功能。
- **基因组邻域：** 如果有组装和注释信息，可检查 `nosD`、`nosF`、`nosY`、`nosL` 等候选同源基因及其上下文。有辅助基因可支持假设；缺失或未注释不能作为自动排除条件。
- **结构复核：** 对分化较大或带复核标记的候选，可独立预测结构并与实验测定的 NosZ 结构（如 [PDB 3SBP](https://www.rcsb.org/structure/3SBP)）比较，检查折叠和候选配体几何。结构预测与 Foldseek 是独立的后续工具，不是本模型的输入；结构相似也不能单独证明活性。

## 5. 使用边界、局限与安全提示

模型使用抽样的注释代理标签开发；模型选择复用了基准测试数据，最终模型尚未经过独立的最终验证。数据组成和正负比例变化可能影响校准和阈值表现。分数不能证明酶活性，原型相似度不能确定系统发育分支；功能确认需要实验验证。只加载可信的本地模型文件：`joblib` 反序列化可能执行代码。

## 6. 许可

仓库代码采用 [MIT 许可证](LICENSE)；外部 ESMC 编码器及权重受其[自身许可与条款](https://huggingface.co/biohub/ESMC-600M)约束。