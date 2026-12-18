import re
import torch

from run_das import MAX_PROMPT_LENGTH, format_arithmetic_prompt


def _parse_numeric_answer(text):
    """Accept a complete numeric answer, with optional commas or punctuation."""
    match = re.fullmatch(r"\s*[-+]?\d[\d,]*[.!]?\s*", text)
    if not match:
        return None
    return int(text.strip().rstrip(".!").replace(",", ""))


def carry_model_intervened_output(row):
    """Model A output: copy source carry, keep base leading sum and ones digit."""
    base_num1 = int(row["Base Num1"])
    base_num2 = int(row["Base Num2"])
    source_num1 = int(row["Source Num1"])
    source_num2 = int(row["Source Num2"])

    base_leading_sum = base_num1 // 10 + base_num2 // 10
    base_ones_digit = (base_num1 % 10 + base_num2 % 10) % 10
    source_carry = (source_num1 % 10 + source_num2 % 10) // 10
    return 10 * (base_leading_sum + source_carry) + base_ones_digit


def _greedy_generate_answer(
    model,
    tokenizer,
    prompt,
    config,
    max_new_tokens,
    intervenable=None,
    source_prompt=None,
    token_position=-1,
):
    """Greedily decode with an optional fixed source-to-base intervention."""
    tokenizer.padding_side = "left"
    base = tokenizer(
        format_arithmetic_prompt(prompt, tokenizer),
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=MAX_PROMPT_LENGTH,
        add_special_tokens=False,
    )
    base_input_ids = base["input_ids"].to(config.device)
    base_attention_mask = base["attention_mask"].to(config.device)

    source_inputs = None
    intervention_pos = None
    if intervenable is not None:
        if source_prompt is None:
            raise ValueError("source_prompt is required for an intervention")
        source = tokenizer(
            format_arithmetic_prompt(source_prompt, tokenizer),
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=MAX_PROMPT_LENGTH,
            add_special_tokens=False,
        )
        source_inputs = {
            "input_ids": source["input_ids"].to(config.device),
            "attention_mask": source["attention_mask"].to(config.device),
        }
        intervention_pos = (
            token_position
            if token_position >= 0
            else MAX_PROMPT_LENGTH + token_position
        )
        if not 0 <= intervention_pos < MAX_PROMPT_LENGTH:
            raise ValueError(f"token_position {token_position} is outside the prompt")

    generated_ids = []
    stop_token_ids = {
        token_id
        for token_id in (
            tokenizer.eos_token_id,
            tokenizer.convert_tokens_to_ids("<|im_end|>"),
        )
        if token_id is not None and token_id != tokenizer.unk_token_id
    }
    for _ in range(max_new_tokens):
        base_inputs = {
            "input_ids": base_input_ids,
            "attention_mask": base_attention_mask,
        }
        if intervenable is None:
            outputs = model(**base_inputs, use_cache=False)
        else:
            _, outputs = intervenable(
                base_inputs,
                [source_inputs],
                {"sources->base": intervention_pos},
                use_cache=False,
            )

        next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        next_token_id = int(next_token.item())
        if next_token_id in stop_token_ids:
            break

        generated_ids.append(next_token_id)
        base_input_ids = torch.cat((base_input_ids, next_token), dim=1)
        next_attention = torch.ones(
            (base_attention_mask.shape[0], 1),
            dtype=base_attention_mask.dtype,
            device=base_attention_mask.device,
        )
        base_attention_mask = torch.cat((base_attention_mask, next_attention), dim=1)

    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
    return generated_text, _parse_numeric_answer(generated_text)


def _evaluate_full_answers(
    model,
    tokenizer,
    test_data,
    config,
    target_column,
    intervenable=None,
    token_position=-1,
    max_new_tokens=8,
):
    records = []
    total_rows = len(test_data)
    model.eval()
    if intervenable is not None:
        intervenable.eval()

    with torch.no_grad():
        for example_index, row in test_data.reset_index(drop=True).iterrows():
            # _greedy_generate_answer applies the same chat template used by
            # DASDataset, so pass the raw arithmetic questions here.
            base_prompt = row["Base prompt"]
            source_prompt = (
                row["Source prompt"]
                if intervenable is not None
                else None
            )
            generated_text, predicted_answer = _greedy_generate_answer(
                model=model,
                tokenizer=tokenizer,
                prompt=base_prompt,
                config=config,
                max_new_tokens=max_new_tokens,
                intervenable=intervenable,
                source_prompt=source_prompt,
                token_position=token_position,
            )
            expected_answer = int(row[target_column])
            high_level_answer = None
            iia_match = None
            if intervenable is not None:
                high_level_answer = carry_model_intervened_output(row)
                if expected_answer != high_level_answer:
                    raise ValueError(
                        "Expected Output After Carry disagrees with the high-level "
                        f"carry model for example {example_index}: "
                        f"CSV={expected_answer}, high-level={high_level_answer}"
                    )
                iia_match = predicted_answer == high_level_answer
            records.append(
                {
                    "example_index": example_index,
                    "high_level_model": "A_carry" if intervenable is not None else None,
                    "base_prompt": row["Base prompt"],
                    "source_prompt": row["Source prompt"],
                    "expected_answer": expected_answer,
                    "high_level_intervened_answer": high_level_answer,
                    "generated_text": generated_text,
                    "predicted_answer": predicted_answer,
                    "exact_match": predicted_answer == expected_answer,
                    "iia_match": iia_match,
                }
            )
            if (example_index + 1) % 25 == 0 or example_index + 1 == total_rows:
                print(f"Full-answer evaluation: {example_index + 1}/{total_rows} examples")

    correct = sum(record["exact_match"] for record in records)
    total = len(records)
    metrics = {
        "exact_accuracy": correct / total if total else 0.0,
        "correct": correct,
        "total": total,
    }
    if intervenable is not None:
        iia_correct = sum(record["iia_match"] for record in records)
        metrics["iia"] = iia_correct / total if total else 0.0
        metrics["iia_correct"] = iia_correct
    return metrics, records


def evaluate_baseline_full_answers(
    model, tokenizer, test_data, config, max_new_tokens=8
):
    """Score full greedy answers on base prompts against the ordinary sums."""
    return _evaluate_full_answers(
        model,
        tokenizer,
        test_data,
        config,
        target_column="Expected Base Output",
        max_new_tokens=max_new_tokens,
    )


def evaluate_intervened_full_answers(
    intervenable,
    tokenizer,
    test_data,
    config,
    token_position,
    max_new_tokens=8,
):
    """Return full-answer accuracy and Model A IIA after source-to-base DAS.

    For each pair, IIA is one exactly when the parsed low-level answer equals
    ``carry_model_intervened_output(row)``.
    """
    return _evaluate_full_answers(
        intervenable.model,
        tokenizer,
        test_data,
        config,
        target_column="Expected Output After Carry",
        intervenable=intervenable,
        token_position=token_position,
        max_new_tokens=max_new_tokens,
    )
