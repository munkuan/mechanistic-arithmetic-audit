import os

import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import Config
from evaluate import (
    evaluate_baseline_full_answers,
    evaluate_intervened_full_answers,
)
from run_das import DASDataset, build_intervenable, custom_collate_fn, train_das


def split_train_validation(train_frame, validation_fraction, seed):
    """Create deterministic fitting and validation splits from train.csv."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    if len(train_frame) < 2:
        raise ValueError("train.csv needs at least two rows for a validation split")

    shuffled = train_frame.sample(frac=1.0, random_state=seed)
    validation_count = max(1, int(round(len(shuffled) * validation_fraction)))
    if validation_count >= len(shuffled):
        raise ValueError("validation split would leave no training examples")

    validation_frame = shuffled.iloc[:validation_count].reset_index(drop=True)
    fitting_frame = shuffled.iloc[validation_count:].reset_index(drop=True)
    return fitting_frame, validation_frame


def save_validation_heatmap(candidate_results, token_positions, best_candidate, output_path):
    """Plot validation IIA for each layer/position candidate."""
    layers = sorted({row["layer"] for row in candidate_results})
    positions = list(token_positions)
    iia_by_cell = {
        (row["layer"], row["pos"]): row["validation_iia"]
        for row in candidate_results
    }
    scores = [
        [iia_by_cell[(layer, position)] for position in positions]
        for layer in layers
    ]

    fig, ax = plt.subplots(
        figsize=(max(6, 1.8 * len(positions)), max(4, 0.45 * len(layers)))
    )
    best_x = positions.index(best_candidate["pos"])
    best_y = layers.index(best_candidate["layer"])
    image = ax.imshow(scores, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(range(len(positions)), labels=[str(position) for position in positions])
    ax.set_yticks(range(len(layers)), labels=[str(layer) for layer in layers])
    ax.set_xlabel("Prompt token position")
    ax.set_ylabel("Transformer layer")
    ax.set_title("Validation IIA: low-level output vs. high-level carry-model output")
    for y in range(len(layers)):
        for x in range(len(positions)):
            text_color = "black" if scores[y][x] >= 0.6 else "white"
            ax.text(
                x,
                y,
                f"{scores[y][x]:.3f}",
                ha="center",
                va="center",
                color=text_color,
            )
    ax.scatter(
        [best_x],
        [best_y],
        marker="*",
        s=240,
        facecolors="none",
        edgecolors="red",
        linewidths=2,
    )
    fig.colorbar(image, ax=ax, label="IIA")
    fig.suptitle(
        f"Selected layer {best_candidate['layer']}, position {best_candidate['pos']} "
        "(highest validation IIA)"
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def add_baseline_predictions(records, baseline_by_example, model_name, layer, position):
    combined = []
    for prediction in records:
        baseline = baseline_by_example[prediction["example_index"]]
        combined.append(
            {
                "model": model_name,
                "layer": layer,
                "pos": position,
                **prediction,
                "baseline_expected_answer": baseline["expected_answer"],
                "baseline_generated_text": baseline["generated_text"],
                "baseline_predicted_answer": baseline["predicted_answer"],
                "baseline_exact_match": baseline["exact_match"],
            }
        )
    return combined


if __name__ == "__main__":
    config = Config()
    torch.manual_seed(config.seed)

    for model_name in config.model_name:
        print(f"\n{'=' * 50}\nLoading Model: {model_name}\n{'=' * 50}")

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=config.dtype, device_map="auto"
        )
        model.eval()

        num_layers = model.config.num_hidden_layers
        layer_start = int(num_layers * 0.25)
        layer_end = int(num_layers * 0.75)
        layers_to_sweep = list(range(layer_start, layer_end))
        if config.max_layers_to_sweep is not None:
            if config.max_layers_to_sweep < 1:
                raise ValueError("max_layers_to_sweep must be positive or None")
            count = min(config.max_layers_to_sweep, len(layers_to_sweep))
            start = (len(layers_to_sweep) - count) // 2
            layers_to_sweep = layers_to_sweep[start : start + count]
        if not layers_to_sweep:
            raise ValueError("No layers selected for the DAS sweep")
        if not config.token_positions:
            raise ValueError("token_positions cannot be empty")

        # Split train.csv before candidate fitting. Validation selects the
        # layer/position; test.csv is held for the final report only.
        all_train_frame = pd.read_csv("train.csv")
        fitting_frame, validation_frame = split_train_validation(
            all_train_frame, config.validation_fraction, config.seed
        )
        train_dataset = DASDataset(fitting_frame, tokenizer)
        validation_dataset = DASDataset(validation_frame, tokenizer)
        test_dataset = DASDataset("test.csv", tokenizer)

        train_loader = DataLoader(
            train_dataset,
            batch_size=config.batch_size,
            shuffle=True,
            collate_fn=custom_collate_fn,
        )

        # Candidate selection uses validation only. Keep the test split out of
        # this loop to avoid choosing a configuration based on test results.
        validation_candidates = []
        best_candidate = None
        best_intervention_state = None
        best_key = None

        for layer in layers_to_sweep:
            for position in config.token_positions:
                print(f"\n--- Candidate layer {layer}, token position {position} ---")
                intervenable = build_intervenable(
                    model, config, layer, position, config.low_rank_dimension
                )
                intervenable = train_das(
                    intervenable,
                    train_loader,
                    config,
                    position,
                )
                validation_full_metrics, _ = evaluate_intervened_full_answers(
                    intervenable,
                    tokenizer,
                    validation_dataset.data,
                    config,
                    token_position=position,
                    max_new_tokens=config.full_answer_max_new_tokens,
                )
                validation_iia = validation_full_metrics["iia"]
                candidate = {
                    "model": model_name,
                    "high_level_model": "A_carry",
                    "layer": layer,
                    "pos": position,
                    "validation_iia": validation_iia,
                    "validation_iia_correct": validation_full_metrics["iia_correct"],
                    "validation_intervened_counterfactual_exact_accuracy": validation_full_metrics[
                        "exact_accuracy"
                    ],
                    "validation_intervened_counterfactual_correct": validation_full_metrics[
                        "correct"
                    ],
                    "validation_examples": validation_full_metrics["total"],
                }
                validation_candidates.append(candidate)
                print(
                    "Validation IIA (low-level output == high-level carry-model output): "
                    f"{validation_full_metrics['iia_correct']}/{validation_full_metrics['total']} "
                    f"({validation_iia:.2%})"
                )

                # IIA is the model-selection criterion. Stable sweep order
                # breaks ties without looking at the test set.
                if best_key is None or validation_iia > best_key:
                    best_key = validation_iia
                    best_candidate = candidate.copy()
                    best_intervention_state = {
                        key: value.detach().cpu().clone()
                        for key, value in intervenable.interventions.state_dict().items()
                    }

                del intervenable
                torch.cuda.empty_cache()

        print(
            "\nSelected configuration by validation IIA: "
            f"layer={best_candidate['layer']}, "
            f"position={best_candidate['pos']}, "
            f"validation IIA={best_candidate['validation_iia']:.2%}"
        )

        os.makedirs("outputs", exist_ok=True)
        model_suffix = model_name.split("/")[-1]
        heatmap_path = f"outputs/das_validation_heatmap_{model_suffix}.png"
        save_validation_heatmap(
            validation_candidates,
            config.token_positions,
            best_candidate,
            heatmap_path,
        )

        # Rebuild only the selected intervention and evaluate it on the fitting
        # and test splits. The test score is not used for selection.
        best_layer = best_candidate["layer"]
        best_position = best_candidate["pos"]
        best_intervenable = build_intervenable(
            model,
            config,
            best_layer,
            best_position,
            config.low_rank_dimension,
        )
        best_intervenable.interventions.load_state_dict(best_intervention_state)

        train_baseline_metrics, train_baseline_predictions = evaluate_baseline_full_answers(
            model,
            tokenizer,
            train_dataset.data,
            config,
            max_new_tokens=config.full_answer_max_new_tokens,
        )
        train_baseline_by_example = {
            row["example_index"]: row for row in train_baseline_predictions
        }
        train_full_metrics, train_full_predictions = evaluate_intervened_full_answers(
            best_intervenable,
            tokenizer,
            train_dataset.data,
            config,
            token_position=best_position,
            max_new_tokens=config.full_answer_max_new_tokens,
        )
        train_iia = train_full_metrics["iia"]
        print(
            "Train IIA (low-level output == high-level carry-model output): "
            f"{train_full_metrics['iia_correct']}/{train_full_metrics['total']} "
            f"({train_iia:.2%})"
        )

        # First use of test.csv is after the validation-based selection.
        test_baseline_metrics, test_baseline_predictions = evaluate_baseline_full_answers(
            model,
            tokenizer,
            test_dataset.data,
            config,
            max_new_tokens=config.full_answer_max_new_tokens,
        )
        test_baseline_by_example = {
            row["example_index"]: row for row in test_baseline_predictions
        }
        test_full_metrics, test_full_predictions = evaluate_intervened_full_answers(
            best_intervenable,
            tokenizer,
            test_dataset.data,
            config,
            token_position=best_position,
            max_new_tokens=config.full_answer_max_new_tokens,
        )
        test_iia = test_full_metrics["iia"]
        print(
            "Test IIA (low-level output == high-level carry-model output): "
            f"{test_full_metrics['iia_correct']}/{test_full_metrics['total']} "
            f"({test_iia:.2%})"
        )

        train_result = {
            "model": model_name,
            "high_level_model": "A_carry",
            "layer": best_layer,
            "pos": best_position,
            "train_iia": train_iia,
            "train_iia_correct": train_full_metrics["iia_correct"],
            "train_baseline_base_exact_accuracy": train_baseline_metrics["exact_accuracy"],
            "train_intervened_counterfactual_exact_accuracy": train_full_metrics[
                "exact_accuracy"
            ],
            "train_intervened_counterfactual_correct": train_full_metrics["correct"],
            "train_examples": train_full_metrics["total"],
            "validation_iia": best_candidate["validation_iia"],
            "validation_iia_correct": best_candidate["validation_iia_correct"],
            "validation_intervened_counterfactual_exact_accuracy": best_candidate[
                "validation_intervened_counterfactual_exact_accuracy"
            ],
            "validation_intervened_counterfactual_correct": best_candidate[
                "validation_intervened_counterfactual_correct"
            ],
            "validation_examples": best_candidate["validation_examples"],
        }
        test_result = {
            "model": model_name,
            "high_level_model": "A_carry",
            "layer": best_layer,
            "pos": best_position,
            "test_iia": test_iia,
            "test_iia_correct": test_full_metrics["iia_correct"],
            "test_baseline_base_exact_accuracy": test_baseline_metrics["exact_accuracy"],
            "test_intervened_counterfactual_exact_accuracy": test_full_metrics[
                "exact_accuracy"
            ],
            "test_intervened_counterfactual_correct": test_full_metrics["correct"],
            "test_examples": test_full_metrics["total"],
            "selected_by_validation_iia": best_candidate["validation_iia"],
        }

        train_full_records = add_baseline_predictions(
            train_full_predictions,
            train_baseline_by_example,
            model_name,
            best_layer,
            best_position,
        )
        test_full_records = add_baseline_predictions(
            test_full_predictions,
            test_baseline_by_example,
            model_name,
            best_layer,
            best_position,
        )

        pd.DataFrame([train_result]).to_csv(
            f"outputs/das_train_results_{model_suffix}.csv", index=False
        )
        pd.DataFrame(train_full_records).to_csv(
            f"outputs/das_train_full_answer_predictions_{model_suffix}.csv",
            index=False,
        )
        pd.DataFrame([test_result]).to_csv(
            f"outputs/das_results_{model_suffix}.csv", index=False
        )
        pd.DataFrame(test_full_records).to_csv(
            f"outputs/das_full_answer_predictions_{model_suffix}.csv",
            index=False,
        )
        print(f"Saved four train/test CSVs and validation heatmap: {heatmap_path}")
