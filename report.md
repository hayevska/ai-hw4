---
title: Homework 4 -- Ukrainian Grade-5 Math with a 4B Model
author: Yustyna Hayevska
course: Artificial Intelligence · UCU
date: 2026-12-13
---

## Summary

The task is to solve Ukrainian math problems for grade 5 with a small language model, Gemma-3-4B or MamayLM-4B. The problems cover 29 topics, such as long division, fractions, rounding and short word problems. The answer is a single number: an integer, a decimal or a fraction. The metric is accuracy, the share of exactly correct answers. The training set has 1,526 problems and the test set 3,561.

Prompting strategies were first compared for both models without training. The best result, 0.8700 validation accuracy, came from Gemma solving each problem twice, once in words and once as a Python program.

Fine-tuning gave a much larger gain. A bigger model, Qwen3-4B, wrote solutions for the training problems, and only solutions with the correct answer were kept. Gemma fine-tuned on them with LoRA reaches 0.9800. A second round with extra data for the three weakest topics reached 0.9867. It was not accepted, because another topic got worse. Both models were selected as final submissions, with private scores of 0.97272 and 0.97954.

## Evaluation

The metric is accuracy: the share of problems where the predicted answer $\hat{y}_i$, after conversion to the standard form, exactly matches the correct answer $y_i$:

$$\text{Accuracy}=\frac{1}{N}\sum_{i=1}^{N}\mathbf{1}\left[\hat{y}_i = y_i\right].$$

Every problem counts equally, and there is no partial credit. The form of the answer also matters: in the validation scoring, 13.8 counts as wrong when the expected answer is the fraction 69/5.

A validation set of 300 training problems was set aside once, with about the same share of each topic as in the full training set ([val_ids.txt](https://github.com/hayevska/ai-hw4/blob/main/results/val_ids.txt)). It is used for every comparison and never for training or prompt examples. One problem changes accuracy by 0.0033, so 95% confidence intervals and the McNemar test are reported for close comparisons.

Every answer is converted to one standard form before scoring: an integer, a decimal with a dot, or a reduced fraction a/b. When the model writes a Python program, the program runs in a sandbox with only basic math modules and time and memory limits, and the last number it prints is the answer ([sandbox.py](https://github.com/hayevska/ai-hw4/blob/main/src/hw4/sandbox.py)). All models run on two Kaggle T4 GPUs with greedy decoding unless stated otherwise. Gemma gave empty answers in plain fp16, so it runs in fp16 with the sensitive additions kept in full precision.

## Prompting

Seven strategies were tested on both models. Few-shot adds three solved problems on the same topic. Program-of-thought (PoT) asks for a Python program (Chen et al., 2023). Self-consistency takes the most common of three answers. CoT + PoT keeps the answer when chain-of-thought (CoT) and PoT agree and votes otherwise.

| Strategy | Gemma | MamayLM |
| --- | ---: | ---: |
| Direct | 0.6067 | 0.6967 |
| CoT | 0.7867 | 0.7700 |
| Plan | 0.7367 | 0.7600 |
| Few-shot (3 examples) | 0.8133 | 0.8033 |
| PoT | 0.6467 | 0.7833 |
| Self-consistency CoT (k = 3) | 0.8100 | not run |
| CoT + PoT | 0.8700 | not run |

Few-shot is the best single prompt for both models, and CoT + PoT is the best overall (0.8700). On PoT, MamayLM is much better than Gemma (0.7833 against 0.6467), because Gemma often writes programs that are too long: 44 of 300 were cut off. The hardest topics are long division and divisibility, where Gemma CoT + PoT reaches only 0.45 and 0.50, while MamayLM PoT solves them all.

![Validation accuracy of all prompting strategies and fine-tuned models](images/prompting_strategies_val.png)

## Fine-tuning

The fine-tuned model writes a short explanation in Ukrainian and then a Python program that prints the answer. Training solutions in this format were written by Qwen3-4B, four per problem. At most two correct solutions per problem were kept. Qwen3-4B solved 1,162 of the 1,226 training problems, which gave 2,264 examples (run A). Run B adds 2,740 examples on problems from generators that I wrote for 15 topics, with answers computed by my code ([synth](https://github.com/hayevska/ai-hw4/tree/main/src/hw4/synth)).

Gemma, the better model with CoT, was fine-tuned with LoRA (Hu et al., 2022): 2 epochs, learning rate 2e-4, batch 16, 30.6 minutes on one T4 for run A. The generated problems did not help. Run B solved 4 fewer validation problems than run A (p = 0.34), and voting over five answers gave no clear gain either. I kept run A with a single answer per problem.

| Run | Training data | Examples | One answer | Vote of 5 answers |
| --- | --- | ---: | ---: | ---: |
| A | Qwen3-4B solutions for training problems | 2,264 | 0.9800 | 0.9767 |
| B | A plus generated problems | 5,004 | 0.9667 | 0.9833 |

## Results and analysis

Each row changes one thing against a reference. All runs are listed in the Appendix.

| Experiment | Reference | Accuracy | Delta | Verdict |
| --- | --- | ---: | ---: | --- |
| MamayLM instead of Gemma, CoT | Gemma CoT | 0.7700 | -0.0167 | Gemma kept |
| Few-shot instead of CoT | Gemma CoT | 0.8133 | +0.0267 | best single prompt |
| Plan instead of CoT | Gemma CoT | 0.7367 | -0.0500 | did not help |
| Self-consistency, k = 3 | Gemma CoT | 0.8100 | +0.0233 | helped |
| CoT + PoT | Gemma CoT | 0.8700 | +0.0833 | best prompting |
| Fine-tuning, run A | Gemma CoT + PoT | 0.9800 | +0.1100 | submission 1 |
| Generated problems added, run B | run A | 0.9667 | -0.0133 | did not help |
| Vote of 5 answers, run A | run A | 0.9767 | -0.0033 | did not help |
| Second round, run C | run A | 0.9867 | +0.0067 | not accepted, submission 2 |

Fine-tuning gave the largest gain: run A solves 33 more validation problems than the best prompt, and every problem in 26 of 29 topics. Its 6 errors are in rounding (3), division by 10 (2) and mixed numbers (1). In two of them only the form is wrong: for "138 : 10" the model writes 13.8 instead of 69/5. Qwen3-4B did not solve such problems, so they are missing from the training data. For example, it solved none of the 12 training problems on rounding to tens.

![Validation accuracy per topic: best prompt against run A](images/per_skill_prompting_vs_sft_A.png)

On the private leaderboard both submissions score about 0.007 below their validation accuracy.

## Unsuccessful experiments

The second round improved the three weakest topics but was not accepted, because another topic got worse ([20_round2](https://github.com/hayevska/ai-hw4/blob/main/notebooks/20_round2.ipynb)). Run C adds data for rounding, division by 10 and mixed numbers. Qwen3-4B tried each problem on these topics 16 times instead of 4, and for unsolved problems it was given the correct answer and asked for a program that computes it. In addition, 600 new problems per topic were generated, which gave 3,855 examples in total.

The acceptance conditions were fixed before training. Run C could lose at most one validation problem overall and one per topic, and had to gain at least two of the 31 problems from the weak topics. It gained 2 problems overall and 5 on the weak topics, and it solved 281 of 300 new generated problems against 193 for run A. However, on the remainder topic it solved only 8 of 11, because its programs simplified the fraction before computing the remainder. I still submitted run C as a second option ([21_round2_test_candidate](https://github.com/hayevska/ai-hw4/blob/main/notebooks/21_round2_test_candidate.ipynb)), and it scored 0.0068 higher than run A on the private leaderboard.

| Problems | Run A | Run C | Only A correct | Only C correct | McNemar p |
| --- | ---: | ---: | ---: | ---: | ---: |
| Validation (300) | 294 | 296 | 3 | 5 | 0.73 |
| Validation, weak topics (31) | 25 | 30 | 0 | 5 | 0.06 |
| New generated problems (300) | 193 | 281 | 10 | 98 | < 0.001 |

![Validation accuracy per topic: run A against run C](images/per_skill_sft_A_vs_C.png)

Two technical problems also occurred: Gemma with CoT was too slow on the test set, and the first upload to Hugging Face contained run B instead of run A, which was then fixed.

## Final model and run instructions

I selected two submissions: submission_single.csv from Gemma-3-4B with the run A adapter ([hayevska/hw4-ukrainian-math-lora](https://huggingface.co/hayevska/hw4-ukrainian-math-lora)) and submission_round2.csv with the run C adapter ([hayevska/hw4-ukrainian-math-lora-c](https://huggingface.co/hayevska/hw4-ukrainian-math-lora-c)). In both, the model writes a program for each problem and its output is the answer.

To reproduce them, install the requirements with uv pip install -r requirements.txt, then run three notebooks on Kaggle with two T4 GPUs, Internet access and the HF_TOKEN secret: [10_overnight_pipeline](https://github.com/hayevska/ai-hw4/blob/main/notebooks/10_overnight_pipeline.ipynb) for submission_single.csv, then [20_round2](https://github.com/hayevska/ai-hw4/blob/main/notebooks/20_round2.ipynb) and [21_round2_test_candidate](https://github.com/hayevska/ai-hw4/blob/main/notebooks/21_round2_test_candidate.ipynb) for submission_round2.csv. All settings are in [RUN.md](https://github.com/hayevska/ai-hw4/blob/main/RUN.md).

## Appendix: all experiments

| Experiment | Decoding | Accuracy | 95% CI | Kaggle private / public |
| --- | --- | ---: | --- | --- |
| Gemma, direct | greedy | 0.6067 | 0.550–0.660 | |
| Gemma, CoT | greedy | 0.7867 | 0.737–0.829 | |
| Gemma, plan | greedy | 0.7367 | 0.684–0.783 | |
| Gemma, few-shot | greedy | 0.8133 | 0.765–0.853 | |
| Gemma, PoT | greedy | 0.6467 | 0.591–0.699 | |
| Gemma, self-consistency CoT | k = 3, T = 0.7 | 0.8100 | 0.762–0.850 | |
| Gemma, CoT + PoT | greedy CoT and PoT, vote | 0.8700 | 0.827–0.903 | |
| MamayLM, direct | greedy | 0.6967 | 0.642–0.746 | |
| MamayLM, CoT | greedy | 0.7700 | 0.719–0.814 | |
| MamayLM, plan | greedy | 0.7600 | 0.709–0.805 | |
| MamayLM, few-shot | greedy | 0.8033 | 0.755–0.844 | |
| MamayLM, PoT | greedy | 0.7833 | 0.733–0.826 | |
| Gemma + LoRA A (selected) | greedy | 0.9800 | 0.957–0.991 | 0.97272 / 0.97284 |
| Gemma + LoRA A | k = 5, T = 0.7 | 0.9767 | 0.953–0.989 | |
| Gemma + LoRA B | greedy | 0.9667 | 0.940–0.982 | |
| Gemma + LoRA B | k = 5, T = 0.7 | 0.9833 | 0.962–0.993 | |
| Gemma + LoRA C, round 2 (selected) | greedy | 0.9867 | 0.966–0.995 | 0.97954 / 0.97659 |

All rows use the fixed validation split (300 rows from train.csv, stratified by skill, seed 42). Kaggle scores are given only for the two selected submissions.

## References

E. J. Hu, Y. Shen, P. Wallis et al. LoRA: Low-Rank Adaptation of Large Language Models. ICLR, 2022.

W. Chen, X. Ma, X. Wang, W. W. Cohen. Program of Thoughts Prompting: Disentangling Computation from Reasoning for Numerical Reasoning Tasks. TMLR, 2023.
