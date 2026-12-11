| id | skill | statement | gold | prediction | program_status | failure_type | program_prints_constant |
|---|---|---|---|---|---|---|---|
| 1206be | D-MUL10 | Обчисли: 138 : 10 | 69/5 | 13.8 | ok | format | False |
| 97f0c2 | D-MUL10 | Обчисли: 287 : 10 | 287/10 | 28.7 | ok | format | False |
| ad9e4d | F-MIXED | Виділи цілу частину неправильного дробу 91/10. | 9 | 1 | ok | wrong_value | False |
| 1d9dd1 | N-ROUND | Округли число 6153 до сотень. | 6200 | 6100 | ok | wrong_value | True |
| 538539 | N-ROUND | Округли число 6755 до десятків. | 6760 | 6800 | ok | wrong_value | True |
| 77f381 | N-ROUND | Округли число 963 до десятків. | 960 | 963 | ok | wrong_value | False |

| failure_type | count |
|---|---|
| wrong_value | 4 |
| format | 2 |
