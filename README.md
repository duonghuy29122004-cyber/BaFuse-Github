# BaFuse

**Academic source-code and methodology release**

BaFuse estimates battery state of health (SoH) at the reference performance test (RPT) used as model input. The research workflow combines multimodal SoH regression, charge-based degradation mode analysis and a scientific literature assistant.

## Dataset and preprocessing

The Oxford Path Dependent Battery Degradation datasets provide 213 accepted observations from 24 cells. Parts 1 and 2 contribute 99 training observations from nine cells and 40 validation observations from three cells. Part 3 contributes 74 external observations from 12 separate cells and a different protocol.

The frozen mapping identifies each cell, RPT and same-cell beginning-of-life (BoL) reference. Step 4 discharge and Step 10 charge voltage curves are linearly resampled to 128 points over normalized sample position. Reference SoH is 100 times the ratio of RPT to BoL Step 4 discharge capacity. Capacity is reconstructed by trapezoidal integration of absolute current over native TestTime. Saved population z-scores are fitted on Train only and predictions are inverse-transformed to SoH percent.

BaFuse uses five physics inputs in this order: nominal cycle age, voltage droop at 50% SoC, discharge voltage slope (20?80%), discharge voltage derivative MAD (10?90%) and discharge voltage contrast (10?30% versus 70?90%).

## Models

| Model | Inputs | Fusion width | Trainable parameters |
|---|---|---:|---:|
| BaFuse | Discharge, charge, physics | 96 | 15,073 |
| ResNet-2M | Discharge, charge | 64 | 32,929 |
| DenseNet-2M | Discharge, charge | 64 | 33,121 |
| ConvNeXt-2M | Discharge, charge | 64 | 37,505 |
| TCN-2M | Discharge, charge | 64 | 18,465 |

BaFuse uses independent CNN1D voltage encoders and a physics MLP. Three 32-dimensional embeddings feed a 96 ? 64 ? 32 ? 1 regression head. The other models use two independent 32-dimensional voltage encoders each.

The table includes TCN-2M from the frozen comparison cohort. The packaged checkpoint runtime covers the first four rows. No verified LSTM-2M selection was found for this cohort.

Training used seeds 42, 123 and 2026, AdamW, a learning rate of 0.001, weight decay of 0.0001, batch size 16 and MSE on normalized SoH. Runs were limited to 300 epochs with patience 35. For the 2M models, validation RMSE determines checkpoint selection. BaFuse is the public name of the checkpoint with internal identifier CNN-3M, seed 123 and epoch 9. Its archived metadata preserves the original research status and conflicting selection descriptions. The current training entry point passes validation MAE to epoch selection and early stopping and uses validation MAE for seed selection. The BaFuse epoch-level history is unavailable in the source run directory.

## Saved results

External evaluation covers 74 same-RPT observations in 12 Part 3 cells. Metrics are calculated over observations. MAE and RMSE are in percentage points.

| Model | MAE | RMSE | R? |
|---|---:|---:|---:|
| BaFuse | 1.0459 | 1.2707 | 0.9071 |
| ResNet-2M | 1.2898 | 1.5965 | 0.8533 |
| DenseNet-2M | 1.0836 | 1.3839 | 0.8898 |
| ConvNeXt-2M | 1.2573 | 1.5405 | 0.8634 |
| TCN-2M | 1.0995 | 1.4139 | 0.8850 |

[The benchmark table](results/benchmark.csv) preserves full precision and the development metrics. BaFuse uses a separately selected checkpoint and the five physics descriptors described above. The TCN comparison comes from the frozen benchmark. The archived frozen prediction file contains the three 2M variants and an earlier CNN-3M evaluation on a different feature set. Reproducing the table from archived predictions requires a separate BaFuse prediction artifact.

## Degradation and scientific explanation

Charge-based PyDMA relates Step 10 low-current curves to same-cell BoL and electrode references to estimate LLI and electrode LAM. These estimates depend on fit quality and the reference curves. The literature assistant provides dense and BM25 retrieval at weights 0.65 and 0.35, respectively. The supplied service code requires an authorized chunk index, embeddings and configured generation and embedding endpoints.

The [G10-Cell2 Charge results](results/degradation.csv) retain QC and same-cell BoL status for accepted SoH observations. This diagnostic table covers one cell.

## Modality contribution analysis

BaFuse fuses three independently encoded modalities. Comparisons with two-modality architectures vary both inputs and architecture. The available historical contribution experiments use a different run lineage. This release makes no quantitative attribution claim for the published checkpoint.

## Source inspection and verification

Use Python 3.10 or later. With the listed dependencies installed, run `python -m scripts.verify_models` from the repository root to verify the packaged checkpoints and scalers. The checkpoint API is `src.inference.runtime.SoHEstimator` and accepts prepared curves. `python -m scripts.verify_frozen --help` lists the required local frozen data inputs for additional checks.

| Path | Contents |
|---|---|
| `src/data`, `src/features` | Curve preprocessing, SoH labels, z-score and physics definitions |
| `src/models`, `src/inference` | Architectures and checkpoint inference |
| `src/training`, `src/evaluation` | Single-seed training loop and observation-level metrics |
| `src/degradation` | Charge-only PyDMA and verified BoL block handling |
| `app/`, `rag/` | Streamlit frozen-observation interface and RAG service |
| `configs/`, `data/manifests/` | Model and dataset provenance |
| `artifacts/`, `results/` | Checkpoints, scalers and verified outputs |
| `docs/` | Architecture, methodology and dataset notes |

The Streamlit entry point is `python -m streamlit run app/dashboard.py` from the repository root. Set `BAFUSE_FROZEN_DATASET` to the authorized frozen array and observation-manifest directory. Set `BAFUSE_PHYSICS_COVERAGE` to the matching authorized physics coverage CSV for BaFuse. The app verifies input hashes and performs checkpoint inference. Its diagnosis panel displays the available saved Charge result, while `src/degradation` contains the live fitting implementation. Raw CSV upload and the end-to-end raw-data preparation and training orchestration are outside this source release.

## Testing

From the repository root, run:

```sh
python -m pip install -r requirements-test.txt
python -m pytest tests/ -v
```

The default suite uses deterministic fixtures and the distributed SoH checkpoints. TCN-2M is checked at architecture level. Set `BAFUSE_FROZEN_DATASET` and `BAFUSE_PHYSICS_COVERAGE` to authorized assets to enable the real-RPT Streamlit integration test. Missing optional assets are reported as skips.

PyDMA tests mock the optimizer and diagnostic library output to check input alignment, thresholds, result handling and signed percentage conversion. RAG tests use synthetic index chunks and mocked HTTP calls. The release loads prebuilt chunks, so it has no document chunking pipeline to test. These tests establish software behavior and do not measure scientific accuracy.

## Data access and limitations

Obtain the Oxford files from their source records and retain the original part, group and data-file organization. The raw dataset, frozen arrays and half-cell references are distributed separately subject to their terms. RAG indexes, papers and model weights have separate distribution requirements.

This work addresses same-RPT SoH estimation. Part 3 gives an external test on the specified cohort and protocol. Reference SoH is reconstructed from laboratory discharge data, and degradation estimates are fit-based diagnostics.

- Raj and Howey, Oxford Path Dependent Battery Degradation Dataset [Part 1](https://ora.ox.ac.uk/objects/uuid%3Ade62b5d2-6154-426d-bcbb-30253ddb7d1e), [Part 2](https://ora.ox.ac.uk/objects/uuid%3Abe3d304e-51fd-4b37-a818-b6fa1ac2ba9d), [Part 3](https://ora.ox.ac.uk/objects/uuid%3A78f66fa8-deb9-468a-86f3-63983a7391a9).
