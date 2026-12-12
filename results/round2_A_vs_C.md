| set | A_correct | C_correct | n | only_A_right | only_C_right | mcnemar_exact_p |
|---|---|---|---|---|---|---|
| val | 294 | 296 | 300 | 3 | 5 | 0.7266 |
| val, weak skills | 25 | 30 | 31 | 0 | 5 | 0.0625 |
| synthetic held-out | 193 | 281 | 300 | 10 | 98 | 0.0 |

| check | passed |
|---|---|
| val_correct_C_at_least_A_minus_1 | True |
| weak_rows_gain_at_least_2 | True |
| no_skill_loses_more_than_1_row | False |

| skill | n | a_correct | c_correct | c_minus_a |
|---|---|---|---|---|
| N-DIVREM | 11 | 11 | 8 | -3 |
| AVG | 12 | 12 | 12 | 0 |
| D-ADD | 11 | 11 | 11 | 0 |
| D-SUB | 12 | 12 | 12 | 0 |
| EQ-ADD-SUB | 12 | 12 | 12 | 0 |
| EQ-MUL | 11 | 11 | 11 | 0 |
| F-REDUCE | 11 | 11 | 11 | 0 |
| G-AREA | 3 | 3 | 3 | 0 |
| G-PERIM | 3 | 3 | 3 | 0 |
| G-VOL | 8 | 8 | 8 | 0 |
| MOTION | 12 | 12 | 12 | 0 |
| N-ADD-MULTI | 12 | 12 | 12 | 0 |
| N-DIV-MULTI | 11 | 11 | 11 | 0 |
| N-DIVTEST | 12 | 12 | 12 | 0 |
| N-GCD | 10 | 10 | 10 | 0 |
| N-LCM | 8 | 8 | 8 | 0 |
| N-MUL-MULTI | 12 | 12 | 12 | 0 |
| N-ORDER | 12 | 12 | 12 | 0 |
| N-POWER | 8 | 8 | 8 | 0 |
| N-SUB-MULTI | 12 | 12 | 12 | 0 |
| P-PCT | 11 | 11 | 11 | 0 |
| U-LEN | 11 | 11 | 11 | 0 |
| U-MASS | 11 | 11 | 11 | 0 |
| U-TIME | 10 | 10 | 10 | 0 |
| WORD-1 | 11 | 11 | 11 | 0 |
| WORD-2 | 12 | 12 | 12 | 0 |
| F-MIXED | 7 | 6 | 7 | 1 |
| D-MUL10 | 12 | 10 | 12 | 2 |
| N-ROUND | 12 | 9 | 11 | 2 |

| skill | n | a_correct | c_correct | c_minus_a |
|---|---|---|---|---|
| N-ROUND | 100 | 72 | 81 | 9 |
| D-MUL10 | 100 | 77 | 100 | 23 |
| F-MIXED | 100 | 44 | 100 | 56 |

| skill | statement | gold | prediction_A | prediction_C | result |
|---|---|---|---|---|---|
| N-ROUND | Округли число 963 до десятків. | 960 | 963 | 970 | both wrong |
| N-DIVREM | Знайди остачу від ділення 298 на 12. | 10 | 10 | 5 | only A right |
| N-DIVREM | Знайди остачу від ділення 46 на 12. | 10 | 10 | 11 | only A right |
| N-DIVREM | Знайди остачу від ділення 222 на 8. | 6 | 6 | 7 | only A right |
| D-MUL10 | Обчисли: 138 : 10 | 69/5 | 13.8 | 69/5 | only C right |
| D-MUL10 | Обчисли: 287 : 10 | 287/10 | 28.7 | 287/10 | only C right |
| F-MIXED | Виділи цілу частину неправильного дробу 91/10. | 9 | 1 | 9 | only C right |
| N-ROUND | Округли число 6755 до десятків. | 6760 | 6800 | 6760 | only C right |
| N-ROUND | Округли число 6153 до сотень. | 6200 | 6100 | 6200 | only C right |
