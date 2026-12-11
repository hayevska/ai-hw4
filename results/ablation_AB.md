| run | decoding | k | n | correct | accuracy | ci95_lo | ci95_hi | train_examples | train_problems | steps | skipped_fp16_steps | train_tokens | final_loss | train_minutes | val_infer_seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | greedy | 1 | 300 | 294 | 0.98 | 0.9571 | 0.9908 | 2264 | 1162 | 284 | 4 | 758508 | 0.0984 | 30.6 | 116.1 |
| A | self-consistency | 5 | 300 | 293 | 0.9767 | 0.9526 | 0.9887 | 2264 | 1162 | 284 | 4 | 758508 | 0.0984 | 30.6 | 596.5 |
| B | greedy | 1 | 300 | 290 | 0.9667 | 0.9397 | 0.9818 | 5004 | 3902 | 626 | 4 | 1634892 | 0.0761 | 64.2 | 132.1 |
| B | self-consistency | 5 | 300 | 295 | 0.9833 | 0.9616 | 0.9929 | 5004 | 3902 | 626 | 4 | 1634892 | 0.0761 | 64.2 | 618.9 |

| decoding | acc_A_minus_B | ci95_lo | ci95_hi | both_right | only_A_right | only_B_right | both_wrong | mcnemar_exact_p |
|---|---|---|---|---|---|---|---|---|
| greedy | 0.0133 | -0.009 | 0.0383 | 287 | 7 | 3 | 3 | 0.3438 |
| self-consistency | -0.0067 | -0.0277 | 0.0122 | 291 | 2 | 4 | 3 | 0.6875 |
