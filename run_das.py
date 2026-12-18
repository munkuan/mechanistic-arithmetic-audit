import torch
import torch.nn as nn
from torch.utils.data import Dataset
from transformers import get_linear_schedule_with_warmup
import pandas as pd

from pyvene import (
    IntervenableModel,
    IntervenableConfig,
    RepresentationConfig,
    BoundlessRotatedSpaceIntervention,
)

MAX_PROMPT_LENGTH = 128
ARITHMETIC_SYSTEM_PROMPT = (
    "Solve the arithmetic problem. Reply with only the final answer as an integer. "
    "Do not include an explanation, label, or any other text."
)


def arithmetic_messages(prompt):
    return [
        {"role": "system", "content": ARITHMETIC_SYSTEM_PROMPT},
        {"role": "user", "content": str(prompt).strip()},
    ]


def format_arithmetic_prompt(prompt, tokenizer):
    """Render a user question with the model's chat template and answer prefix."""
    return tokenizer.apply_chat_template(
        arithmetic_messages(prompt),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def encode_arithmetic_target(prompt, answer, tokenizer):
    """Encode the exact assistant continuation, including its end-of-turn token."""
    messages = arithmetic_messages(prompt)
    prompt_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    complete_ids = tokenizer.apply_chat_template(
        messages + [{"role": "assistant", "content": str(int(answer))}],
        tokenize=True,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    if complete_ids[: len(prompt_ids)] != prompt_ids:
        raise ValueError(
            "The model chat template did not preserve the generation prompt as "
            "the prefix of the completed answer."
        )
    target_ids = complete_ids[len(prompt_ids) :]
    if not target_ids:
        raise ValueError("The tokenized assistant answer is empty")
    return torch.tensor(target_ids, dtype=torch.long)


class DASDataset(Dataset):
    def __init__(self, data_file, tokenizer):
        self.data = (
            data_file.copy()
            if isinstance(data_file, pd.DataFrame)
            else pd.read_csv(data_file)
        )
        self.tokenizer = tokenizer
        # Keep prompt positions fixed so configured intervention positions
        # refer to the same prompt token in every example.
        self.tokenizer.padding_side = "left"

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        max_length = MAX_PROMPT_LENGTH
        # Format both examples identically and reserve a stable prompt length.
        base_prompt = format_arithmetic_prompt(
            self.data.iloc[idx]["Base prompt"], self.tokenizer
        )
        source_prompt = format_arithmetic_prompt(
            self.data.iloc[idx]["Source prompt"], self.tokenizer
        )

        base_encoding = self.tokenizer(
            base_prompt,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=max_length,
            add_special_tokens=False,
        )
        source_encoding = self.tokenizer(
            source_prompt,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=max_length,
            add_special_tokens=False,
        )

        # Tokenize the answer in the same chat-template context as generation.
        # This also teaches the model to end the assistant turn after the number.
        expected_token_ids = encode_arithmetic_target(
            self.data.iloc[idx]["Base prompt"],
            self.data.iloc[idx]["Expected Output After Carry"],
            self.tokenizer,
        )

        return {
            "base_input_ids": base_encoding["input_ids"].squeeze(),
            "base_attention_mask": base_encoding["attention_mask"].squeeze(),
            "source_input_ids": source_encoding["input_ids"].squeeze(),
            "source_attention_mask": source_encoding["attention_mask"].squeeze(),
            "target_token_ids": expected_token_ids,
            "pad_token_id": self.tokenizer.pad_token_id,
        }

def custom_collate_fn(batch):
    base_input_ids = torch.stack([item["base_input_ids"] for item in batch])
    base_attention_mask = torch.stack([item["base_attention_mask"] for item in batch])
    source_input_ids = torch.stack([item["source_input_ids"] for item in batch])
    source_attention_mask = torch.stack([item["source_attention_mask"] for item in batch])
    target_sequences = [item["target_token_ids"] for item in batch]
    pad_token_ids = {item["pad_token_id"] for item in batch}
    if len(pad_token_ids) != 1 or None in pad_token_ids:
        raise ValueError("All examples need the same, defined tokenizer pad_token_id")
    pad_token_id = pad_token_ids.pop()

    max_target_length = max(sequence.numel() for sequence in target_sequences)
    target_labels = torch.full(
        (len(batch), max_target_length), -100, dtype=torch.long
    )
    # Teacher forcing uses all answer tokens except the one currently being
    # predicted. Right padding is masked so it cannot affect the loss.
    target_prefix_ids = torch.full(
        (len(batch), max_target_length - 1), pad_token_id, dtype=torch.long
    )
    target_prefix_attention_mask = torch.zeros(
        (len(batch), max_target_length - 1), dtype=torch.long
    )
    for row, target_ids in enumerate(target_sequences):
        target_length = target_ids.numel()
        target_labels[row, :target_length] = target_ids
        prefix_length = target_length - 1
        if prefix_length:
            target_prefix_ids[row, :prefix_length] = target_ids[:-1]
            target_prefix_attention_mask[row, :prefix_length] = 1

    return {
        "base_input_ids": base_input_ids,
        "base_attention_mask": base_attention_mask,
        "source_input_ids": source_input_ids,
        "source_attention_mask": source_attention_mask,
        "target_labels": target_labels,
        "target_prefix_ids": target_prefix_ids,
        "target_prefix_attention_mask": target_prefix_attention_mask,
    }

def build_intervenable(model, config, layer, token_position, rank_dim):
    intervenable_config = IntervenableConfig(
        model_type=type(model),
        representations=[
            RepresentationConfig(
                layer=layer,
                component="block_output",
                unit="pos",
                max_number_of_units=1,
                low_rank_dimension=rank_dim,
                intervention_type=BoundlessRotatedSpaceIntervention,
            )
        ],
        intervention_types=BoundlessRotatedSpaceIntervention,
    )
    intervenable = IntervenableModel(intervenable_config, model)
    intervenable.set_device(config.device)
    intervenable.disable_model_gradients()
    return intervenable

def train_das(intervenable, train_loader, config, token_position):
    params = []
    for k,v in intervenable.interventions.items():
        params.extend(v.parameters())

    optimizer = torch.optim.Adam(params, lr=config.learning_rate)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=min(config.num_warmup_steps, config.num_train_steps),
        num_training_steps=config.num_train_steps
    )
    criterion = nn.CrossEntropyLoss(ignore_index=-100)
    temp_scheduler = torch.linspace(
        config.temperature_start, config.temperature_end, config.num_train_steps
    ).to(config.device)

    global_step = 0

    for epoch in range(1000):
        for batch in train_loader:
            if global_step >= config.num_train_steps:
                break

            base_input_ids = batch["base_input_ids"].to(config.device)
            base_attention_mask = batch["base_attention_mask"].to(config.device)
            source_input_ids = batch["source_input_ids"].to(config.device)
            source_attention_mask = batch["source_attention_mask"].to(config.device)
            target_labels = batch["target_labels"].to(config.device)
            target_prefix_ids = batch["target_prefix_ids"].to(config.device)
            target_prefix_attention_mask = batch[
                "target_prefix_attention_mask"
            ].to(config.device)

            # Predict the complete answer with teacher forcing: the prompt
            # predicts token 1, then each prior target token predicts the next.
            base_input_ids = torch.cat([base_input_ids, target_prefix_ids], dim=1)
            base_attention_mask = torch.cat(
                [base_attention_mask, target_prefix_attention_mask], dim=1
            )

            intervenable.set_temperature(temp_scheduler[global_step])

            # DAS positions are defined relative to the fixed-length prompt,
            # even though teacher-forced answer tokens extend the base input.
            abs_pos = (
                token_position
                if token_position >= 0
                else MAX_PROMPT_LENGTH + token_position
            )

            _, counterfactual_outputs = intervenable(
                {
                    "input_ids": base_input_ids,
                    "attention_mask": base_attention_mask,
                    "use_cache": False,
                },
                [{
                    "input_ids": source_input_ids,
                    "attention_mask": source_attention_mask,
                    "use_cache": False,
                }],
                # Scalar positions are expanded by pyvene across the batch.
                {"sources->base": abs_pos},
            )

            # The first answer token is predicted at the final prompt position.
            # The following positions predict the remaining answer tokens.
            answer_start = MAX_PROMPT_LENGTH - 1
            answer_end = answer_start + target_labels.shape[1]
            answer_logits = counterfactual_outputs.logits[
                :, answer_start:answer_end, :
            ]
            loss = criterion(
                answer_logits.reshape(-1, answer_logits.shape[-1]),
                target_labels.reshape(-1),
            )

            loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            global_step += 1

            if global_step % 200 == 0:
                print(f"  Step {global_step}: full-answer loss={loss.item():.4f}")

    return intervenable
