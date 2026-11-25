# Sprint 3: Model training (Kaggle/Colab)

| | |
| --- | --- |
| **Jira sprint** | Sprint 3 – Model training ([board](https://riddhimas24cseu0137.atlassian.net/jira/software/projects/NIB/boards/268)) |
| **Dates (IST)** | Tue 24 Nov 2026, 00:15 – 02:15 |
| **Closed on board** | Tue 24 Nov 2026, 13:30 |
| **Sprint goal** | All three models trained on FoodSeg103 on free GPUs and loaded by the backend (no demo mode), with metrics for the comparison. |
| **Committed** | 22 points (7 issues) |
| **Completed** | 22 points: all Done |

## Sprint backlog

| Key | Type | Summary | Pts | Status |
| --- | --- | --- | ---: | --- |
| NIB-23 | Story | Training notebook for Kaggle and Colab | 8 | Done |
| NIB-24 | Research Item | Verify FoodSeg103 source, splits and class IDs | 1 | Done |
| NIB-25 | Task | Quick-run pipeline test on Kaggle GPU | 1 | Done |
| NIB-26 | Task | Train baseline U-Net (Kaggle) | 3 | Done |
| NIB-27 | Task | Train Attention U-Net with ResNet34 encoder (Colab) | 3 | Done |
| NIB-28 | Task | Train DeepLabV3+ with ResNet34 encoder (Colab) | 3 | Done |
| NIB-29 | Story | Weight verification script and automatic metrics merge | 3 | Done |
| | | **Total** | **22** | |

All issues belong to the epic NIB-4 Model training & evaluation. Acceptance criteria are in the
[product backlog](product-backlog.md).

## Outcome

Test results on the official FoodSeg103 test split (2,135 images), from
`backend/weights/metrics_*.json`:

| Model | mIoU | Pixel accuracy |
| --- | ---: | ---: |
| U-Net (baseline, from scratch) | 6.4 % | 62.5 % |
| Attention U-Net (ResNet34) | 10.6 % | 68.9 % |
| DeepLabV3+ (ResNet34) | 21.0 % | 73.2 % |

**Later update (25 Nov 2026):** DeepLabV3+ was retrained on Kaggle for 40 epochs at 512 px
(3 h 21 min on a T4). It reached **29.9 % mIoU / 76.0 % pixel accuracy**, and it replaced the
Sprint 3 model in the app.

## Definition of Done

The team-wide [Definition of Done](definition-of-done.md).

## Burndown

| Point in time | Remaining points |
| --- | ---: |
| Sprint start (24 Nov, 00:15) | 22 |
| Sprint closed (24 Nov, 13:30) | 0 |

Intermediate values were not recorded here. Jira's **Reports → Burndown chart** for this
sprint has the exact timeline.

## Review notes

_To fill in._
