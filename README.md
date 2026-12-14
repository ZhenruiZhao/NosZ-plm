# NosZ PLM sequence screening

[中文版](README_CN.md)

Screen protein FASTA sequences using a frozen ESMC-600M encoder, a linear SVM, and a sigmoid calibrator. This tool ranks candidates for further study; it does not establish enzyme activity or assign a phylogenetic clade. The model was developed using sampled annotation-derived proxy labels and has not undergone independent final-model validation. Scores and thresholds can shift under a different sequence distribution or label prevalence.

## Requirements and installation

- Python 3.13 and an NVIDIA CUDA GPU; the encoder requires several GB of GPU memory. Long sequences may require more.
- Install a PyTorch 2.11.0 build appropriate for your CUDA system following the [PyTorch installation instructions](https://pytorch.org/get-started/locally/), then install the remaining pinned dependencies:

```bash
python -m pip install -r requirements.txt
```

Alternatively, create the Conda environment with `conda env create -f environment.yml`; ensure that the installed PyTorch build supports your GPU. Initial execution downloads the pinned [biohub/ESMC-600M](https://huggingface.co/biohub/ESMC-600M) encoder into the Hugging Face cache. Network access and any model access terms apply. The encoder is not distributed in this repository. This implementation uses Transformers, matching the production encoder; it does not use the separate `esm` API.

## Run

```bash
python predict_nosz.py --input examples/sample_input.faa --output predictions.tsv --prototype-similarities
```

Use `--batch-tokens 512` to reduce batching memory, or `--encoder-dir PATH` for a local copy of the **same pinned encoder revision**. A single long sequence can still exceed available GPU memory. Input IDs are the first whitespace-delimited token of each FASTA header and must be unique. A terminal `*` is removed; B, J, O, U are mapped to X; Z is retained. Invalid sequences receive an `invalid` tier. Sequences longer than 1,800 residues are embedded in nonoverlapping windows and combined by residue count. Lengths outside 200–1,199 residues are flagged as outside the training range.

The TSV is sorted by score and includes `seq_id`, `length`, `raw_score`, `calibrated_prob`, `tier`, `flags`, and `novelty_review`. `calibrated_prob` concerns the sampled proxy labels, not the probability of biochemical activity or a guaranteed precision in new datasets. `high_score` and `exploratory` use fixed development thresholds; `low_score` and `invalid` complete the tier set. `novelty_review` marks high-score geometric outliers relative to known prototypes and cannot establish a new clade. Optional cosine similarities to the three prototypes are descriptive and do not assign clades.

The bundled example FASTA contains UniProt entries [P19573](https://www.uniprot.org/uniprotkb/P19573/entry), [Q51705](https://www.uniprot.org/uniprotkb/Q51705/entry), and [P69905](https://www.uniprot.org/uniprotkb/P69905/entry); the last is a non-NosZ control. `examples/sample_output.tsv` is an actual inference run, not an accuracy benchmark; numerical values may vary slightly across hardware and software.

## License

Repository code is provided under the [MIT License](LICENSE). The external ESMC encoder and its weights are subject to their own [license and terms](https://huggingface.co/biohub/ESMC-600M); the repository license does not replace them. Only load trusted local model files: joblib artifacts can execute code when loaded.
