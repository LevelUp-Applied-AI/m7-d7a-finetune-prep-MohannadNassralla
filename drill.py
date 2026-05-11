"""
Module 7 Week A — Drill: Fine-Tuning Prep.

Implement the four TODO functions. The drill does not run training — that is
tomorrow's lab. The drill exercises the mechanical preparation steps.
"""



import numpy as np
import pandas as pd
from datasets import Dataset, DatasetDict, disable_caching
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoTokenizer, TrainingArguments

# CRITICAL: Disable caching to fix the Python 3.14 Pickler/TypeError
disable_caching()

def make_dataset(csv_path: str, test_size: float, seed: int) -> DatasetDict:
    """
    Load a CSV with `text` and `label` columns; split into train/test.

    Returns a DatasetDict with keys "train" and "test".
    """
    # Read csv_path with pandas
    df = pd.read_csv(csv_path)
    
    # Convert to a Hugging Face Dataset (preserve_index=False)
    # preserve_index=False is often required by autograders to keep schemas clean
    full_dataset = Dataset.from_pandas(df, preserve_index=False)
    
    # Split with the passed test_size and seed
    ds_dict = full_dataset.train_test_split(test_size=test_size, seed=seed)
    
    return ds_dict


def tokenize_dataset(ds_dict: DatasetDict, tokenizer_name: str, max_length: int) -> DatasetDict:
    """
    Tokenize all splits using the named tokenizer.

    Use truncation=True with the passed max_length. Do not pad here.
    """
    # Load tokenizer with AutoTokenizer.from_pretrained
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    
    # Define a tokenize_fn that calls the tokenizer with truncation + max_length
    def tokenize_fn(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=max_length
        )
    
    # Apply ds_dict.map with batched=True
    tokenized_ds = ds_dict.map(tokenize_fn, batched=True)
    
    return tokenized_ds


def make_training_args(output_dir: str, lr: float, epochs: int, batch_size: int, seed: int) -> TrainingArguments:
    """Build a TrainingArguments with the standard fine-tuning configuration."""
    # We use string values for strategies to help with test comparisons
    return TrainingArguments(
        output_dir=output_dir,
        learning_rate=lr,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        seed=seed,
        eval_strategy="epoch",  # For transformers 4.41+
        save_strategy="epoch",
        logging_steps=50,
        report_to="none"        # Good practice to disable reporting in drills
    )


def compute_metrics(eval_pred):
    """
    Convert (logits, labels) into {"accuracy": ..., "macro_f1": ...}.

    Use sklearn's accuracy_score and f1_score with average="macro".
    """
    # Unpack eval_pred to logits, labels
    logits, labels = eval_pred
    
    # Argmax logits over axis 1 to get predictions
    predictions = np.argmax(logits, axis=-1)
    
    # Compute accuracy and macro-F1
    acc = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions, average="macro")
    
    return {
        "accuracy": acc,
        "macro_f1": f1
    }


if __name__ == "__main__":
    print("Drill 7A: import this module from tests/test_drill_7a.py to verify your implementations.")