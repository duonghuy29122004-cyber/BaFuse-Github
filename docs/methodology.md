# Methodology

## SoH and physics

Discharge Step 4 and charge Step 10 are resampled by linear interpolation over normalized row position. Reference SoH is `100 ? Q_RPT / Q_BoL` for the same physical cell. The verified Step 4 integral uses absolute current and native TestTime. The Oxford live measurement path uses minutes, with integration divided by 60 to obtain Ah. Population z-scores are fitted on Train.

| Physics input | Definition | Unit |
|---|---|---|
| Nominal cycle age | Verified RPT ordinal ? 48 for documented cycling schedules | Cycles |
| Voltage droop at 50% SoC | Last rest voltage minus interpolated voltage 10 seconds into the nominal ?1.5 A pulse | V |
| Discharge voltage slope | Least-squares slope over normalized progress 20?80% | V per unit progress |
| Voltage derivative MAD | 1.4826 ? MAD of central differences over progress 10?90% | V per unit progress |
| Voltage contrast | Mean voltage at 10?30% minus mean voltage at 70?90% | V |

Pulse steps are 21/22 for Parts 1?2 and 19/20 for Part 3. Source and timing checks gate feature eligibility. Inference requires the full feature vector for BaFuse.

## Charge degradation

PyDMA fits the charge pseudo-OCV V(Q) for RPT and same-cell BoL using charge half-cell references. The pipeline selects a monotone capacity segment and verifies TestTime. Each fit requires RMSE strictly below 15 mV and at least three accepted runs within ten attempts. The library returns fitted parameters for comparison. LLI, LAMa and LAMc are fit-derived diagnostic estimates. The checked-in CSV contains saved estimates. The Charge module provides the live fit path when referenced data and dependencies are available.

## RAG

The service combines dense retrieval (0.65) and BM25 (0.35) and requests generation from a configured endpoint. Source citations refer to retrieved chunks. The index and model service are separate dependencies. Generated explanations supplement the engineering outputs.

## Evaluation

MAE and RMSE are observation-level SoH percentage-point errors. R? uses variation about the observed partition mean. Selection uses development Validation. The frozen Part 3 comparison is evaluated on separate cells under a different protocol.
