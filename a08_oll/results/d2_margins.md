# D2: T9 winner-to-runner-up margins (Amendment v1.3)

## Units

- **aggregation:** mean over the 2,000 scoring transitions
- **dimensions:** summed over D=64 dimensions
- **per_transition_value:** negative log-density of one transition (summed over D=64)
- **t9_attribution_line:** t9_attribution.py:111  float(nll.mean()) -> mean over batch
- **lens_line:** lens.py:88-99  raw_nll returns per-transition tensor (B,); 0.5 * per_dim.sum(-1) -> summed over D=64
- **conclusion:** stored 'mixed' NLL is a per-transition MEAN (over 2,000 transitions), each transition summed over D=64 dimensions

Winner / runner-up chosen among {HL, HP, HLP} (H0 excluded). Gap = runner-up mixed NLL - winner mixed NLL, in **mean nats per transition** (summed over D=64). Total = gap x 2,000. n10 = ceil(10 / gap).

## Per-seed margins

| cond | seed | winner | runner-up | gap/trans (nats) | gap total (nats) | n10 |
|---|---|---|---|---|---|---|
| C1 | 0 | HLP | HP | 22.5571 | 45114.24 | 1 |
| C1 | 1 | HLP | HP | 26.2118 | 52423.51 | 1 |
| C1 | 2 | HLP | HP | 13.7423 | 27484.59 | 1 |
| C1 | 3 | HLP | HP | 13.0325 | 26065.08 | 1 |
| C1 | 4 | HLP | HP | 2.4722 | 4944.49 | 5 |
| C1 | 5 | HLP | HL | 32.6252 | 65250.41 | 1 |
| C2 | 0 | HL | HLP | 2.5831 | 5166.17 | 4 |
| C2 | 1 | HP | HLP | 0.1380 | 275.94 | 73 |
| C2 | 2 | HL | HLP | 4.4117 | 8823.41 | 3 |
| C2 | 3 | HL | HLP | 1.7980 | 3595.98 | 6 |
| C2 | 4 | HL | HLP | 3.1158 | 6231.67 | 4 |
| C2 | 5 | HL | HP | 6.1009 | 12201.72 | 2 |
| C4 | 0 | HL | HLP | 13.9181 | 27836.18 | 1 |
| C4 | 1 | HL | HLP | 8.7591 | 17518.23 | 2 |
| C4 | 2 | HL | HLP | 5.4514 | 10902.89 | 2 |
| C4 | 3 | HL | HLP | 16.3410 | 32681.92 | 1 |
| C4 | 4 | HL | HP | 28.1066 | 56213.13 | 1 |
| C4 | 5 | HL | HLP | 8.5893 | 17178.56 | 2 |
| C5 | 0 | HP | HLP | 0.6795 | 1358.96 | 15 |
| C5 | 1 | HP | HLP | 0.4210 | 841.98 | 24 |
| C5 | 2 | HP | HLP | 2.2984 | 4596.83 | 5 |
| C5 | 3 | HP | HLP | 2.1095 | 4218.93 | 5 |
| C5 | 4 | HP | HLP | 5.8822 | 11764.34 | 2 |
| C5 | 5 | HLP | HP | 5.4063 | 10812.59 | 2 |
| C7 | 0 | HP | HLP | 16.2507 | 32501.36 | 1 |
| C7 | 1 | HP | HLP | 16.6359 | 33271.80 | 1 |
| C7 | 2 | HP | HLP | 17.2673 | 34534.61 | 1 |
| C7 | 3 | HP | HLP | 11.5414 | 23082.84 | 1 |
| C7 | 4 | HP | HLP | 15.4128 | 30825.58 | 1 |
| C7 | 5 | HP | HLP | 17.8732 | 35746.34 | 1 |
| C12 | 0 | HLP | HL | 5.7439 | 11487.82 | 2 |
| C12 | 1 | HLP | HL | 11.6005 | 23200.97 | 1 |
| C12 | 2 | HLP | HL | 7.6497 | 15299.35 | 2 |
| C12 | 3 | HLP | HL | 5.5287 | 11057.40 | 2 |
| C12 | 4 | HLP | HL | 6.6046 | 13209.27 | 2 |
| C12 | 5 | HLP | HL | 2.2628 | 4525.60 | 5 |

## Summary (gap per transition, nats)

'median n10' = ceil(10 / median gap). Per-seed n10 values are in the table above.

| cond | min | median | max | median n10 | effectively tied |
|---|---|---|---|---|---|
| C1 | 2.4722 | 18.1497 | 32.6252 | 1 | False |
| C2 | 0.1380 | 2.8495 | 6.1009 | 4 | False |
| C4 | 5.4514 | 11.3386 | 28.1066 | 1 | False |
| C5 | 0.4210 | 2.2039 | 5.8822 | 5 | False |
| C7 | 11.5414 | 16.4433 | 17.8732 | 1 | False |
| C12 | 2.2628 | 6.1743 | 11.6005 | 2 | False |

## Winner vs best accepted-set non-winner (C5, C7, C12)

### C5 (accepted = ['HP', 'HLP'])

| seed | winner | best non-winner | gap/trans (nats) | gap total (nats) | n10 |
|---|---|---|---|---|---|
| 0 | HP | HLP | 0.6795 | 1358.96 | 15 |
| 1 | HP | HLP | 0.4210 | 841.98 | 24 |
| 2 | HP | HLP | 2.2984 | 4596.83 | 5 |
| 3 | HP | HLP | 2.1095 | 4218.93 | 5 |
| 4 | HP | HLP | 5.8822 | 11764.34 | 2 |
| 5 | HLP | HP | 5.4063 | 10812.59 | 2 |

### C7 (accepted = ['HP', 'HLP'])

| seed | winner | best non-winner | gap/trans (nats) | gap total (nats) | n10 |
|---|---|---|---|---|---|
| 0 | HP | HLP | 16.2507 | 32501.36 | 1 |
| 1 | HP | HLP | 16.6359 | 33271.80 | 1 |
| 2 | HP | HLP | 17.2673 | 34534.61 | 1 |
| 3 | HP | HLP | 11.5414 | 23082.84 | 1 |
| 4 | HP | HLP | 15.4128 | 30825.58 | 1 |
| 5 | HP | HLP | 17.8732 | 35746.34 | 1 |

### C12 (accepted = ['HP', 'HLP'])

| seed | winner | best non-winner | gap/trans (nats) | gap total (nats) | n10 |
|---|---|---|---|---|---|
| 0 | HLP | HP | 25.3372 | 50674.42 | 1 |
| 1 | HLP | HP | 12.5455 | 25091.03 | 1 |
| 2 | HLP | HP | 10.9634 | 21926.83 | 1 |
| 3 | HLP | HP | 12.8065 | 25612.98 | 1 |
| 4 | HLP | HP | 28.9090 | 57817.96 | 1 |
| 5 | HLP | HP | 21.1430 | 42286.04 | 1 |

## Winner vs strict v1.1 label (C5 HL, C7 HLP, C12 HP)

### C5 (strict = HL)

| seed | winner | strict label | gap/trans (nats) | gap total (nats) | n10 |
|---|---|---|---|---|---|
| 0 | HP | HL | 18.4144 | 36828.87 | 1 |
| 1 | HP | HL | 15.0600 | 30120.04 | 1 |
| 2 | HP | HL | 24.4758 | 48951.52 | 1 |
| 3 | HP | HL | 31.2841 | 62568.12 | 1 |
| 4 | HP | HL | 39.9158 | 79831.51 | 1 |
| 5 | HLP | HL | 18.4381 | 36876.22 | 1 |

### C7 (strict = HLP)

| seed | winner | strict label | gap/trans (nats) | gap total (nats) | n10 |
|---|---|---|---|---|---|
| 0 | HP | HLP | 16.2507 | 32501.36 | 1 |
| 1 | HP | HLP | 16.6359 | 33271.80 | 1 |
| 2 | HP | HLP | 17.2673 | 34534.61 | 1 |
| 3 | HP | HLP | 11.5414 | 23082.84 | 1 |
| 4 | HP | HLP | 15.4128 | 30825.58 | 1 |
| 5 | HP | HLP | 17.8732 | 35746.34 | 1 |

### C12 (strict = HP)

| seed | winner | strict label | gap/trans (nats) | gap total (nats) | n10 |
|---|---|---|---|---|---|
| 0 | HLP | HP | 25.3372 | 50674.42 | 1 |
| 1 | HLP | HP | 12.5455 | 25091.03 | 1 |
| 2 | HLP | HP | 10.9634 | 21926.83 | 1 |
| 3 | HLP | HP | 12.8065 | 25612.98 | 1 |
| 4 | HLP | HP | 28.9090 | 57817.96 | 1 |
| 5 | HLP | HP | 21.1430 | 42286.04 | 1 |
