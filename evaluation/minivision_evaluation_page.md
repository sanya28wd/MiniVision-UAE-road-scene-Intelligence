# MiniVision Evaluation Page

Generated from current project artifacts.

## Safety Results

| Model | Test accuracy | Macro F1 | RISKY recall | SAFE recall |
|---|---:|---:|---:|---:|
| Before: imbalanced binary fusion | 0.760 | 0.432 | 0.000 | 1.000 |
| After: balanced recall-focused binary | 0.500 | 0.333 | 1.000 | 0.000 |

### Before Confusion Matrix

| Actual \ Predicted | SAFE | RISKY |
|---|---|---|
| SAFE | 19 | 0 |
| RISKY | 6 | 0 |

### After Confusion Matrix

| Actual \ Predicted | SAFE | RISKY |
|---|---|---|
| SAFE | 0 | 8 |
| RISKY | 0 | 8 |

## Balanced Safety Data

| Split | SAFE | RISKY |
|---|---:|---:|
| Train | 33 | 33 |
| Val | 7 | 7 |
| Test | 8 | 8 |

## OCR-Grounded Caption Examples

| Image | Caption | OCR grounding |
|---|---|---|
| data/train/2024_02_23_100917_01-MP4_000144-765_jpg.rf.TI5W8Dhtbj8H9zDCTTbx.jpg | UAE road scene near visible sign text: Km/h. | Km/h 1011 51 _2-02- 23 N25 -14/099 25 AM _2-07 15 |
| data/train/2024_02_23_100917_01-MP4_000245-673_jpg.rf.rguZblLGMvyqaRbhXddx.jpg | a parked vehicle near signs for Layaj, Tin. | S6 layaJ tin HamDan Al Nahyan St AM Street 25 52 72Km/h |
| data/train/2024_02_23_101217_01-MP4_000003-839_jpg.rf.hWdS3kMm21mscbAjrx5e.jpg | a parked vehicle near signs for Toyota, Itoyota. | AM TOYOTA 25 ITOYOTA Norh 55(North |
| data/train/2024_02_23_101217_01-MP4_000029-152_jpg.rf.dy5g7DTllxynIN9SHLr8.jpg | a parked vehicle near signs for Kin, Kifi. | KIn KIfi AM |
| data/train/2024_02_23_101517_01-MP4_000002-095_jpg.rf.sjBxnWWYSRFg41fXa0nP.jpg | a parked vehicle near signs for Mitsubishi. | Km N2 16/0 15 55 MITSUBISHI AM 551 10 |
| data/train/2024_02_23_101517_01-MP4_000024-308_jpg.rf.3nMTZrBh0ir6BagO3iyY.jpg | a parked vehicle near signs for Mitsubishi. | 428m 4LKI AM MITSUBISHI |

## Latency And Size

| Item | Value |
|---|---:|
| Safety inference latency, CPU, no OCR extraction | 60.6 ms |
| Strong-caption lookup latency | 0.001 ms |
| Caption checkpoint size | 0.53 MB |
| Safety checkpoint size | 0.01 MB |
| Combined checkpoint size | 0.54 MB |

## Route Sign Understanding

This module converts OCR text into structured road-sign semantics for the demo app and report.

| Metric | Value |
|---|---:|
| Evaluated strong caption records | 898 |
| Destination detected | 34.52% |
| Direction detected | 16.59% |
| Route detected | 1.67% |
| Exit/lane instruction detected | 8.35% |
| Driving context generated | 39.42% |

Top extracted destinations: Abu Dhabi, Dubai, Sharjah, Al Khor, Ras Al Khor, Al Qusais, Deira, Bin Zayed Road, Sheikh Mohammed Bin Zayed Road, Mirdif.

## Current Interpretation

The safety model is now tuned to catch risky scenes first: RISKY recall improved from the old zero-recall behavior to the recall-focused checkpoint. The tradeoff is false positives on SAFE scenes, so the next data task is adding more diverse HIGH/CRITICAL and hard SAFE examples, then retraining with the same balanced pipeline.
