# NosZ PLM: Protein Language Model Screening for NosZ

[简体中文](README_CN.md)

NosZ PLM screens genome and metagenome protein FASTA files for candidate nitrous oxide reductases (NosZ). A frozen **ESMC-600M** encoder, linear SVM and sigmoid calibrator support high-throughput screening and candidate ranking. Predictions prioritize candidates; functional confirmation requires conserved-site and biological-context evidence.

## 1. Why a protein language model for NosZ?

BLAST, DIAMOND, MMseqs2 and HMMER help identify related proteins through sequence or profile searches. Highly divergent candidates can be harder to interpret from local similarity alone. NosZ PLM adds a complementary view using representations from a pretrained protein language model.

| Aspect | Sequence or profile search | NosZ PLM |
| --- | --- | --- |
| Evidence | Similarity to reference sequences or profiles | ESMC-600M sequence representations and a linear SVM |
| Candidate ranking | Alignment or profile scores | Complementary scores from learned sequence representations |
| Workflow | Direct search or permissive prefilter | Frozen encoder; screen a FASTA directly or rank prefiltered candidates |

ESMC-600M represents amino acid sequences in a learned feature space that can capture relationships beyond local sequence matches. The goal is to use these representations to support identification of divergent NosZ candidates. `novelty_review` highlights high-scoring candidates that are geometrically distant from the reference prototypes for closer inspection.

The current release uses sequence input only and does not require 3D structural features. Detailed methods and benchmark evaluations will be presented in a forthcoming paper.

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
| `raw_score` | Linear SVM decision score. The default decision boundary is `0`: positive scores favor the NosZ-candidate class and negative scores favor the non-NosZ class. Higher scores indicate higher priority for review; assess candidates using conserved sites and biological context. The program assigns `tier` from `calibrated_prob`, rather than an independently configured raw-score cutoff. |
| `calibrated_prob` | Sigmoid-calibrated score for sampled annotation-derived proxy labels; not a probability of biochemical activity. |
| `tier` | Assigned from `calibrated_prob` using the thresholds summarized below. |
| `flags` | Semicolon-separated input and domain-of-applicability flags listed below. |
| `novelty_review` | Geometric review flag, **not** a new-clade assignment or a separate classifier. |
| `cladeI_cos`, `cladeII_cos`, `cladeIII_cos` | Optional cosine similarities to the respective `cladeI`, `cladeII` and `cladeIII` positive reference prototypes. Each prototype is a normalized mean of normalized reference embeddings; the largest cosine does not assign a clade. |

| `tier` | Exact rule on `calibrated_prob` | Equivalent `raw_score` reference (rounded) |
| --- | --- | --- |
| `high_score` | `>= 0.4430408410069678` | `>= 0.0406` |
| `exploratory` | `>= 0.0003656675160107154` and `< 0.4430408410069678` | `>= -0.7969` and `< 0.0406` |
| `low_score` | `< 0.0003656675160107154` | `< -0.7969` |
| `invalid` | Empty or unsupported input; score fields are empty. | No score |

`novelty_review = 1` when `tier = high_score` and the maximum of the three prototype cosines is below approximately `0.9656`. Otherwise it is 0, including invalid records; 0 for an invalid record does not mean it was assessed. All possible `flags` are `terminal_stop_removed`, `ambiguous_BJOU_to_X`, `outside_training_length_range` and `windowed_embedding`; an empty value means none was set.

The `raw_score` values are reference cutoffs calculated by inverting the stored sigmoid calibrator and rounded to four decimals. The SVM boundary at zero and the screening tier thresholds serve different purposes. The exact probability thresholds are in [assets/config.json](assets/config.json); the exact novelty threshold is stored in `assets/model.joblib`. Near a boundary, use the program's `tier` and `novelty_review` output rather than rounded reference values.

### Actual example output

Values are rounded from [examples/sample_output.tsv](examples/sample_output.tsv), where the full output is available; `—` denotes an empty `flags` field. IDs are public UniProt entries [P19573](https://www.uniprot.org/uniprotkb/P19573/entry), [Q51705](https://www.uniprot.org/uniprotkb/Q51705/entry) and non-NosZ control [P69905](https://www.uniprot.org/uniprotkb/P69905/entry).

| seq_id | length | raw_score | calibrated_prob | tier | flags | novelty_review | cladeI_cos | cladeII_cos | cladeIII_cos |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: |
| sp&#124;P19573&#124;NOSZ_STUST | 638 | 2.6723 | 1.0000 | high_score | — | 0 | 0.9970 | 0.9862 | 0.9320 |
| sp&#124;Q51705&#124;NOSZ_PARDE | 652 | 2.2671 | 1.0000 | high_score | — | 0 | 0.9976 | 0.9868 | 0.9412 |
| sp&#124;P69905&#124;HBA_HUMAN | 142 | -1.7732 | 4.71e-08 | low_score | outside_training_length_range | 0 | 0.6268 | 0.6185 | 0.4423 |

The reference NosZ entries score higher and are closer to the prototypes than this control, which is also outside the training length range. The table illustrates how to read the output.

### Two-step assessment

**1. Prioritize.** Review `high_score` sequences first. A `novelty_review = 1` record is geometrically distant from the prototypes and deserves closer review, but is not automatically a divergent NosZ or a new clade. `exploratory` records can be retained for follow-up based on research goals or supporting evidence, including genomic context when available. `low_score` records fall below the screening threshold, but are not proven non-NosZ; `invalid` records must be corrected and rerun. For flagged sequences consider fragments, truncation or fused domains.

**2. Review independent biological evidence.**

- **Copper sites:** For classical full-length NosZ, inspect the CuZ domain's seven histidine ligands and the CuA domain's conserved copper ligands, including cysteines, histidines and methionine. Patterns such as `CxxxC` and `HxxxM` are clues, not universal or sufficient tests; align to curated references and inspect residue positions. If one site is missing, check completeness and genomic context without assuming function or discarding the candidate.
- **Alternative annotations:** Examine plausible unrelated or related copper proteins and β-propeller proteins, including YncE, MTO/SBP56, CoxB/cupredoxins and multicopper oxidases. A shared fold or motif alone is insufficient to assign function.
- **Genomic neighborhood:** When assembly and annotation are available, inspect candidate `nosD`, `nosF`, `nosY` or `nosL` homologs and their context. Their presence supports a hypothesis; absence or missing annotations is not an automatic exclusion.
- **Structure:** For divergent or flagged candidates, independently predicted structures and a structural comparison with experimentally determined NosZ, such as [PDB 3SBP](https://www.rcsb.org/structure/3SBP), may help assess fold and candidate ligand geometry. Structure prediction and Foldseek are separate follow-up tools, not inputs to this model; similarity alone does not establish activity.

## 5. Scope, limitations and security

The model uses annotation-derived training labels. Differences in species composition or class prevalence can affect calibration and default thresholds. Scores and prototype similarities support candidate ranking and interpretation alongside conserved-site analysis, phylogenetic placement and experimental validation. Load only trusted local model files: `joblib` deserialization can execute code.

## 6. License

Repository code is provided under the [MIT License](LICENSE). The external ESMC encoder and weights are governed by their own [license and terms](https://huggingface.co/biohub/ESMC-600M).
