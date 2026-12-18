# Causal Arithmetic: Auditing LLM Addition Mechanisms

This repository contains the official code for auditing how Large Language Models (LLMs) internally perform multi-digit addition. While models can output the correct sum, it is unclear *how* they compute it internally. 

The project describes three candidate high-level causal models of addition:

1. **Model A (Carry):** The model computes leading digits independently, detects if the ones-column produces a carry, and adds it. 
2. **Model B (Leading Digits):** The model computes the leading digits (hundreds/tens) completely separately from the ones digit.
3. **Model C (Ones-Sum):** The model computes the full ones-column sum (0–18) as a single unit, deriving both the final ones digit and the carry from it.

## Methodology
We employ **DAS** (via `pyvene`) to discover distributed subspaces within the model's hidden states that encode these intermediate variables (e.g., the carry bit). By performing **interchange interventions** (swapping the learned subspaces between base and source inputs) we measure **Interchange Intervention Accuracy (IIA)**. 

The current implementation formally evaluates **Model A (Carry)**. For each base/source pair it computes the high-level intervened answer by copying the source carry into the base computation while retaining the base leading-digit sum and base ones digit:

`H_A(b ← c_s) = 10 × (tens_sum_b + carry_s) + ones_digit_b`

After greedy decoding with the learned low-level intervention, IIA is the proportion of examples where the parsed neural answer equals this high-level answer. Since DAS intervenes on a learned subspace, this is the distributed form (DIIA). The code also checks that this computed answer matches `Expected Output After Carry`. Models B and C are described as hypotheses but do not yet have separate structural intervention functions or IIA scores.

## Running in Google Colab

Open [`colab_run.ipynb`](colab_run.ipynb) in Colab for a one-model layer/position search over the full middle-half layer range. The notebook installs dependencies, checks the data, chooses a candidate using a validation split, and saves four train/test CSVs plus a validation heatmap under `outputs/`. By default, upload a ZIP of the project source and CSVs (exclude `venv/` and `__pycache__/`) so Colab uses these code changes; switch `USE_GITHUB_CLONE` on after you push the changes to GitHub.

The main script splits `train.csv` deterministically into an 80% fitting subset and a 20% validation subset. It selects the layer/position with the highest validation IIA, then evaluates only that selected candidate on the fitting and test subsets. The train CSVs contain the fitting subset; validation rows are kept separate for selection. The heatmap shows validation IIA and marks the selected cell. The test set is not used to select the candidate.

## Interpretation notes

DAS is optimized with teacher-forced cross-entropy over **all answer tokens** of the counterfactual answer. Prompts use each model tokenizer's chat template with a system instruction to return only the integer; training tokenization includes the assistant end-of-turn token so the model is trained to stop after the answer. During training, the base prompt is extended by the preceding answer tokens so the loss supervises every next-token prediction. This full-answer loss is a training objective, not IIA: IIA is computed separately by comparing the complete greedy-decoded neural answer after intervention with the high-level Model A output. The paired examples also vary in both operands, so a source-to-base intervention can transfer information beyond the ones-column carry. Treat scores as exploratory evidence; they do not by themselves identify which complete causal model the network implements.

