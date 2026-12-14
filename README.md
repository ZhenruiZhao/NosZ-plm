# NosZ PLM: Protein Language Model Screening for NosZ

[简体中文](README_CN.md)

NosZ PLM screens genome and metagenome protein FASTA files for candidate nitrous oxide reductases (NosZ). A frozen **ESMC-600M** encoder, linear SVM and sigmoid calibrator support high-throughput screening and candidate ranking. Predictions prioritize candidates; functional confirmation requires conserved-site and biological-context evidence.

## 1. Why a protein language model for NosZ?

Conventional searches with BLAST, DIAMOND, MMseqs2 or HMMER are valuable for detecting related sequences, but performance can become difficult to interpret for highly divergent proteins and low-similarity “twilight zone” hits. Relaxing significance or similarity thresholds may recover candidates while also admitting unrelated proteins. Different tools use different alignment or profile models and scoring rules.

| Aspect | Sequence or profile search | NosZ PLM |
| --- | --- | --- |
| Evidence | Similarity to sequences or profiles | Protein language model embedding and a trained linear classifier |
| Divergent candidates | Weak matches can be hard to resolve | Provides a complementary score for investigation; sensitivity in any dataset is not guaranteed |
| Structural information | May be considered separately | Embeddings may encode structure-related signals; no structure is supplied to this classifier |
| Workflow | Reference search or permissive prefilter | Frozen encoder, no fine-tuning needed; can rank an input FASTA or complement a prefilter |

The research goal is to explore whether learned representations, which may capture evolutionary and structural signals, can complement existing annotation and improve NosZ identification. This release does **not** read 3D structures or use structural alignments as model features. The SVM and prototype outlier flag are tools for prioritization; improved distant-homology detection or reduced false positives compared with a strong baseline has not been established. [Research on protein language models and remote homology](https://pmc.ncbi.nlm.nih.gov/articles/PMC11344590/) provides broader context.

## 2. Requirements and installation

- Python 3.13 and an NVIDIA CUDA GPU; the encoder requires several GB of GPU memory, and long sequences can need more.
- Install a CUDA-compatible PyTorch 2.11.0 build following the [PyTorch instructions](https://pytorch.org/get-started/locally/), then install the pinned dependencies:

```bash
python -m pip install -r requirements.txt
```

Alternatively, run `conda env create -f environment.yml` and ensure that the installed PyTorch supports your GPU. The fixed revision of [biohub/ESMC-600M](https://huggingface.co/biohub/ESMC-600M) downloads into the Hugging Face cache on first use, subject to network access and model terms. Encoder weights are not bundled. The production implementation uses **Transformers**, not the separate `esm` API.

## 3. Quick start and usage

```bash
python predict_nosz.py --input examples/sample_input.faa --output predictions.tsv --prototype-similarities
```

- `--input` and `--output` are required and must be different files. `--prototype-similarities` adds the three cosine columns.
- `--batch-tokens 512` reduces batch size; `--encoder-dir PATH` uses a local copy of the **same pinned revision**. Even one long sequence can exceed available GPU memory.
- The sequence ID is the first whitespace-delimited FASTA header token and must be unique. One terminal `*` is removed; B/J/O/U are mapped to X and Z is retained. Empty or unsupported sequences are marked invalid.
- Sequences longer than 1,800 amino acids are split into nonoverlapping windows and combined by residue-weighted averaging. Lengths outside 200–1,199 amino acids are flagged as outside the training range.

## 4. Interpret results and assess NosZ candidates

### Output fields and decision thresholds

| Field | Meaning |
| --- | --- |
| `seq_id`, `length` | FASTA ID and length after removal of a terminal stop. |
| `raw_score` | Linear SVM decision score, useful for ranking. The program does **not** apply an independently configured raw-score cutoff. |
| `calibrated_prob` | Sigmoid-calibrated score for sampled annotation-derived proxy labels; not a probability of biochemical activity. |
| `tier` | Calculated from `calibrated_prob` using the exact rules below. |
| `flags` | Semicolon-separated input and domain-of-applicability flags listed below. |
| `novelty_review` | Geometric review flag, **not** a new-clade assignment or a separate classifier. |
| `cladeI_cos`, `cladeII_cos`, `cladeIII_cos` | Optional cosine similarities to the respective `cladeI`, `cladeII` and `cladeIII` positive reference prototypes. Each prototype is a normalized mean of normalized reference embeddings; the largest cosine does not assign a clade. |

| `tier` | Exact rule on `calibrated_prob` |
| --- | --- |
| `high_score` | `>= 0.4430408410069678` |
| `exploratory` | `>= 0.0003656675160107154` and `< 0.4430408410069678` |
| `low_score` | `< 0.0003656675160107154` |
| `invalid` | Empty or unsupported input; score fields are empty. |

`novelty_review = 1` **only if** `tier = high_score` and the maximum of the three prototype cosines is strictly `< 0.9656257629394531`. Otherwise it is 0, including invalid records; 0 for an invalid record does not mean it was assessed. All possible `flags` are `terminal_stop_removed`, `ambiguous_BJOU_to_X`, `outside_training_length_range` and `windowed_embedding`; an empty value means none was set.

### Actual example output

These values are copied from [examples/sample_output.tsv](examples/sample_output.tsv); `—` denotes an empty `flags` field. IDs are public UniProt entries [P19573](https://www.uniprot.org/uniprotkb/P19573/entry), [Q51705](https://www.uniprot.org/uniprotkb/Q51705/entry) and non-NosZ control [P69905](https://www.uniprot.org/uniprotkb/P69905/entry).

| seq_id | length | raw_score | calibrated_prob | tier | flags | novelty_review | cladeI_cos | cladeII_cos | cladeIII_cos |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: |
| sp&#124;P19573&#124;NOSZ_STUST | 638 | 2.6722906715210017 | 0.9999999999589992 | high_score | — | 0 | 0.9970289721014824 | 0.9862380113141166 | 0.9319954166221585 |
| sp&#124;Q51705&#124;NOSZ_PARDE | 652 | 2.267087181741967 | 0.9999999983117218 | high_score | — | 0 | 0.9976262939457312 | 0.9867588660758989 | 0.941174166430362 |
| sp&#124;P69905&#124;HBA_HUMAN | 142 | -1.773160070843776 | 4.709742904971622e-08 | low_score | outside_training_length_range | 0 | 0.6267665592167608 | 0.6185077433914725 | 0.4423363248046125 |

The two reference NosZ entries score higher and have higher prototype similarities than this control. The control is also outside the training length range. These examples show how to read the table; they are not an accuracy evaluation.

### Two-step assessment

**1. Prioritize.** Review `high_score` sequences first. A `novelty_review = 1` record is geometrically distant from the prototypes and deserves closer review, but is not automatically a divergent NosZ or a new clade. `exploratory` records can be retained for follow-up based on research goals or supporting evidence, including genomic context when available. `low_score` records fall below the screening threshold, but are not proven non-NosZ; `invalid` records must be corrected and rerun. For flagged sequences consider fragments, truncation or fused domains.

**2. Review independent biological evidence.**

- **Copper sites:** For classical full-length NosZ, inspect the CuZ domain's seven histidine ligands and the CuA domain's conserved copper ligands, including cysteines, histidines and methionine. Patterns such as `CxxxC` and `HxxxM` are clues, not universal or sufficient tests; align to curated references and inspect residue positions. If one site is missing, check completeness and genomic context without assuming function or discarding the candidate. See the [functional assembly study](https://pmc.ncbi.nlm.nih.gov/articles/PMC6601269/).
- **Alternative annotations:** Examine plausible unrelated or related copper proteins and β-propeller proteins, including YncE, MTO/SBP56, CoxB/cupredoxins and multicopper oxidases. A shared fold or motif alone is insufficient to assign function.
- **Genomic neighborhood:** When assembly and annotation are available, inspect candidate `nosD`, `nosF`, `nosY` or `nosL` homologs and their context. Their presence supports a hypothesis; absence or missing annotations is not an automatic exclusion.
- **Structure:** For divergent or flagged candidates, independently predicted structures and a structural comparison with experimentally determined NosZ, such as [PDB 3SBP](https://www.rcsb.org/structure/3SBP), may help assess fold and candidate ligand geometry. Structure prediction and Foldseek are separate follow-up tools, not inputs to this model; similarity alone does not establish activity.

## 5. Scope, limitations and security

The classifier was developed with sampled, annotation-derived proxy labels; its final model has not undergone independent final-model validation, and model selection reused benchmark data. Dataset composition and class prevalence can change calibration and operating performance. Scores do not establish enzymatic activity, and prototype similarity does not determine phylogenetic clade. Experimental validation is required for functional confirmation. Load only trusted local model files: `joblib` deserialization can execute code.

## 6. License

Repository code is provided under the [MIT License](LICENSE). The external ESMC encoder and weights are governed by their own [license and terms](https://huggingface.co/biohub/ESMC-600M).