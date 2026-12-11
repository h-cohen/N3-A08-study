# T9 gate under spec v1.2 (W3) + W2 confusion table

- winner = best mixed-visitation raw V1 NLL among {HL, HP, HLP} (H0 excluded); margin = runner-up NLL - winner NLL (nats).
- dev seeds (t9.json): [0, 1, 2]; dev-B seeds (t9_devB.json): [3, 4, 5].

## W3 gate (accepted set, >= 2 of 3 seeds per seed group)

| condition | accepted set | dev winners (0/1/2) | dev wins | dev pass | dev-B winners (3/4/5) | dev-B wins | dev-B pass |
|---|---|---|---|---|---|---|---|
| C4 | ['HL'] | HL / HL / HL | 3/3 | True | HL / HL / HL | 3/3 | True |
| C5 | ['HP', 'HLP'] | HP / HP / HP | 3/3 | True | HP / HP / HLP | 3/3 | True |
| C7 | ['HP', 'HLP'] | HP / HP / HP | 3/3 | True | HP / HP / HP | 3/3 | True |
| C12 | ['HP', 'HLP'] | HLP / HLP / HLP | 3/3 | True | HLP / HLP / HLP | 3/3 | True |

## W2 lens-vs-pages confusion table (winner counts, seeds 0-5)

| condition | HL wins | HP wins | HLP wins |
|---|---|---|---|
| C1 | 0 | 0 | 6 |
| C2 | 5 | 1 | 0 |
| C4 | 6 | 0 | 0 |
| C5 | 0 | 5 | 1 |
| C7 | 0 | 6 | 0 |
| C12 | 0 | 0 | 6 |

## Per-seed mixed NLL margin (winner vs runner-up, nats)

| condition | seed | winner | margin |
|---|---|---|---|
| C1 | 0 | HLP | 22.5571 |
| C1 | 1 | HLP | 26.2118 |
| C1 | 2 | HLP | 13.7423 |
| C1 | 3 | HLP | 13.0325 |
| C1 | 4 | HLP | 2.4722 |
| C1 | 5 | HLP | 32.6252 |
| C2 | 0 | HL | 2.5831 |
| C2 | 1 | HP | 0.1380 |
| C2 | 2 | HL | 4.4117 |
| C2 | 3 | HL | 1.7980 |
| C2 | 4 | HL | 3.1158 |
| C2 | 5 | HL | 6.1009 |
| C4 | 0 | HL | 13.9181 |
| C4 | 1 | HL | 8.7591 |
| C4 | 2 | HL | 5.4514 |
| C4 | 3 | HL | 16.3410 |
| C4 | 4 | HL | 28.1066 |
| C4 | 5 | HL | 8.5893 |
| C5 | 0 | HP | 0.6795 |
| C5 | 1 | HP | 0.4210 |
| C5 | 2 | HP | 2.2984 |
| C5 | 3 | HP | 2.1095 |
| C5 | 4 | HP | 5.8822 |
| C5 | 5 | HLP | 5.4063 |
| C7 | 0 | HP | 16.2507 |
| C7 | 1 | HP | 16.6359 |
| C7 | 2 | HP | 17.2673 |
| C7 | 3 | HP | 11.5414 |
| C7 | 4 | HP | 15.4128 |
| C7 | 5 | HP | 17.8732 |
| C12 | 0 | HLP | 5.7439 |
| C12 | 1 | HLP | 11.6005 |
| C12 | 2 | HLP | 7.6497 |
| C12 | 3 | HLP | 5.5287 |
| C12 | 4 | HLP | 6.6046 |
| C12 | 5 | HLP | 2.2628 |
