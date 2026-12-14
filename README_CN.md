# NosZ PLM：用于 NosZ 筛选的蛋白语言模型

[English](README.md)

NosZ PLM 面向基因组和宏基因组蛋白 FASTA，筛选可能编码氧化亚氮还原酶（NosZ）的候选序列。工具结合冻结的 **ESMC-600M** 编码器、线性 SVM 与 sigmoid 校准器，支持高通量初筛和候选排序。预测用于确定候选优先级；功能确认需要结合保守位点及生物学上下文证据。

## 1. 为什么需要蛋白语言模型筛选 NosZ？

BLAST、DIAMOND、MMseqs2 和 HMMER 等工具通过序列或轮廓搜索帮助识别相关蛋白。对于分化较大的候选，仅凭局部相似性有时较难判读。NosZ PLM 利用预训练蛋白语言模型的表征，为候选排序提供补充视角。

| 方面 | 序列或轮廓搜索 | NosZ PLM |
| --- | --- | --- |
| 使用的证据 | 与参考序列或轮廓的相似性 | ESMC-600M 序列表征和线性 SVM |
| 候选排序 | 比对或轮廓得分 | 基于学习得到的序列表征提供补充评分 |
| 工作流 | 直接搜索或宽松预筛 | 冻结编码器；可直接筛选 FASTA，也可对预筛候选进行排序 |

ESMC-600M 将氨基酸序列表示为学习得到的特征，可捕捉局部序列匹配之外的关联。我们希望利用这些表征辅助识别分化较大的 NosZ 候选。`novelty_review` 用于提示与参考原型在几何空间中距离较远的高分候选，便于重点核查。

当前版本仅使用序列输入，不依赖三维结构特征；详细的方法设计与基准评测将在后续论文中发布。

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
| `raw_score` | 线性 SVM 判别分数，默认决策边界为 `0`：正分倾向 NosZ 候选类别，负分倾向非 NosZ 类别；分数越高，复核优先级越高。该分数用于候选判定和排序，仍需结合保守位点与生物学上下文核查。程序依据 `calibrated_prob` 分配 `tier`，没有独立配置原始分数截断值。 |
| `calibrated_prob` | 基于抽样注释代理标签校准的 sigmoid 分数，并非生化活性概率。 |
| `tier` | 根据 `calibrated_prob` 按下表所示阈值分层。 |
| `flags` | 以下列出的输入处理与适用范围标记，多个标记以分号分隔。 |
| `novelty_review` | 几何离群复核标记，**不是**新分支判定或独立分类器。 |
| `cladeI_cos`、`cladeII_cos`、`cladeIII_cos` | 可选列，分别为与 `cladeI`、`cladeII`、`cladeIII` 阳性参考原型的余弦相似度。每个原型是先归一化参考表征、求均值后再归一化得到；最大余弦值不能直接指定分支。 |

| `tier` | 对 `calibrated_prob` 的精确规则 | 等效 `raw_score` 参考值（四舍五入） |
| --- | --- | --- |
| `high_score` | `>= 0.4430408410069678` | `>= 0.0406` |
| `exploratory` | `>= 0.0003656675160107154` 且 `< 0.4430408410069678` | `>= -0.7969` 且 `< 0.0406` |
| `low_score` | `< 0.0003656675160107154` | `< -0.7969` |
| `invalid` | 空序列或包含不支持的字符；分数列为空。 | 无分数 |

当 `tier = high_score` 且三个原型余弦相似度的最大值低于约 `0.9656` 时，`novelty_review = 1`；否则为 0，包含无效记录，因此无效记录的 0 不表示已经评估。`flags` 所有可能的标记为 `terminal_stop_removed`、`ambiguous_BJOU_to_X`、`outside_training_length_range`、`windowed_embedding`；空值表示没有触发标记。

表中的 `raw_score` 参考值由保存的 sigmoid 校准器反算，并四舍五入至四位小数。SVM 的零点边界和筛选分层阈值用途不同。精确概率阈值见 [assets/config.json](assets/config.json)，精确的离群阈值存于 `assets/model.joblib`。接近边界时，请以程序输出的 `tier` 和 `novelty_review` 为准。

### 实际示例输出

下表数值经四舍五入；完整输出原值见 [examples/sample_output.tsv](examples/sample_output.tsv)，`—` 代表 `flags` 空值。序列为 UniProt 公开条目 [P19573](https://www.uniprot.org/uniprotkb/P19573/entry)、[Q51705](https://www.uniprot.org/uniprotkb/Q51705/entry)，以及非 NosZ 对照 [P69905](https://www.uniprot.org/uniprotkb/P69905/entry)。

| seq_id | length | raw_score | calibrated_prob | tier | flags | novelty_review | cladeI_cos | cladeII_cos | cladeIII_cos |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: |
| sp&#124;P19573&#124;NOSZ_STUST | 638 | 2.6723 | 1.0000 | high_score | — | 0 | 0.9970 | 0.9862 | 0.9320 |
| sp&#124;Q51705&#124;NOSZ_PARDE | 652 | 2.2671 | 1.0000 | high_score | — | 0 | 0.9976 | 0.9868 | 0.9412 |
| sp&#124;P69905&#124;HBA_HUMAN | 142 | -1.7732 | 4.71e-08 | low_score | outside_training_length_range | 0 | 0.6268 | 0.6185 | 0.4423 |

两条 NosZ 参考序列的分数和原型相似度均高于此对照；该对照的长度也超出训练范围。此表展示结果的阅读方式。

### 两步法复核

**第一步：排序与分层初筛。** 优先核查 `high_score`。若 `novelty_review = 1`，说明该序列在几何空间中远离三个原型，值得进一步复核，但不能据此认定为远源 NosZ 或新分支。`exploratory` 可根据研究需要及可获得的基因组上下文等证据保留跟进。`low_score` 未达到筛选阈值，但不能证明不是 NosZ；`invalid` 需要修正输入后重跑。有标记时应考虑片段、截短或结构域融合对分数的影响。

**第二步：核查独立生物学证据。**

- **铜结合位点：** 对经典全长 NosZ，核查 CuZ 域的七个组氨酸配体，以及 CuA 域保守的半胱氨酸、组氨酸和甲硫氨酸等配体。`CxxxC`、`HxxxM` 等模式仅供提示，并非普适或充分判据；应与可靠参考序列比对并检查残基位置。若缺少一侧位点，应检查序列完整性和基因组上下文，不能直接推定功能或直接排除。
- **排查其他注释：** 结合完整序列、结构域和位点，排查 YncE、MTO/SBP56、CoxB/cupredoxin、多铜氧化酶及其他铜蛋白或 β-螺旋桨蛋白。共享折叠或基序不足以确定功能。
- **基因组邻域：** 如果有组装和注释信息，可检查 `nosD`、`nosF`、`nosY`、`nosL` 等候选同源基因及其上下文。有辅助基因可支持假设；缺失或未注释不能作为自动排除条件。
- **结构复核：** 对分化较大或带复核标记的候选，可独立预测结构并与实验测定的 NosZ 结构（如 [PDB 3SBP](https://www.rcsb.org/structure/3SBP)）比较，检查折叠和候选配体几何。结构预测与 Foldseek 是独立的后续工具，不是本模型的输入；结构相似也不能单独证明活性。

## 5. 使用边界、局限与安全提示

模型基于注释整理得到的训练标签构建；不同物种组成或正负例比例可能影响校准和默认阈值的表现。输出分数与原型相似度用于候选排序和辅助判读，应结合保守位点分析、系统发育定位及实验功能验证。仅加载可信的本地模型文件：`joblib` 反序列化存在代码执行风险。

## 6. 许可

仓库代码采用 [MIT 许可证](LICENSE)；外部 ESMC 编码器及权重受其[自身许可与条款](https://huggingface.co/biohub/ESMC-600M)约束。
