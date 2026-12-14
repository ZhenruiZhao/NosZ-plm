# NosZ PLM 序列筛选工具

[English](README.md)

本工具使用冻结的 ESMC-600M 编码器、线性 SVM 和 sigmoid 校准器筛选蛋白 FASTA。结果用于排列候选序列，不能证明酶活性，也不能直接判定系统发育分支。模型采用抽样的注释代理标签开发，最终模型尚未经过独立验证；序列分布或标签比例改变时，分数和阈值的表现可能改变。

## 环境与安装

- Python 3.13 和支持 CUDA 的 NVIDIA GPU；编码器需要数 GB 显存，长序列可能需要更多。
- 按 [PyTorch 官方安装说明](https://pytorch.org/get-started/locally/)安装适合本机 CUDA 的 PyTorch 2.11.0，然后安装其余固定版本依赖：

```bash
python -m pip install -r requirements.txt
```

也可使用 `conda env create -f environment.yml` 创建环境，并确认安装的 PyTorch 支持 GPU。首次运行从 Hugging Face 下载固定版本的 [biohub/ESMC-600M](https://huggingface.co/biohub/ESMC-600M) 到本机缓存，需要网络并遵守模型的使用条款；仓库不包含该底座权重。本实现沿用生产模型使用的 Transformers 编码器，不使用独立的 `esm` API。

## 运行

```bash
python predict_nosz.py --input examples/sample_input.faa --output predictions.tsv --prototype-similarities
```

显存不足时可尝试 `--batch-tokens 512`；也可通过 `--encoder-dir PATH` 指定**相同固定版本**编码器的本地副本。单条长序列仍可能超出显存。FASTA ID 取标题中第一个空白字符之前的部分，必须唯一。末尾 `*` 会被去除；B、J、O、U 转为 X，Z 保留。无效序列标为 `invalid`。超过 1,800 个残基的序列按不重叠窗口编码，并按残基数加权平均；长度不在 200–1,199 范围内会标记为超出训练范围。

TSV 按分数排序，包含 `seq_id`、`length`、`raw_score`、`calibrated_prob`、`tier`、`flags` 和 `novelty_review`。`calibrated_prob` 对应抽样的代理标签，并非生化活性的概率，也不能保证新数据中的精确率。`high_score` 和 `exploratory` 使用开发阶段固定阈值，另外还有 `low_score` 和 `invalid`。`novelty_review` 表示高分序列相对已知原型的几何离群，不能确立新分支。可选的三个原型余弦相似度仅供描述，不能直接指定分支。

示例 FASTA 来自 UniProt 公开条目 [P19573](https://www.uniprot.org/uniprotkb/P19573/entry)、[Q51705](https://www.uniprot.org/uniprotkb/Q51705/entry) 和 [P69905](https://www.uniprot.org/uniprotkb/P69905/entry)，最后一条为非 NosZ 对照。`examples/sample_output.tsv` 由实际运行生成，不是准确率评估；不同软硬件上的数值可能略有差异。

## 许可

仓库代码采用 [MIT 许可证](LICENSE)。外部 ESMC 编码器及权重受其[自身许可与条款](https://huggingface.co/biohub/ESMC-600M)约束，仓库许可证不能替代这些条款。仅加载可信的本地模型文件：加载 joblib 文件可能执行代码。
