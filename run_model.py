# run_model.py
"""
Loads the Amazon Polarity dataset, loads the Qwen2-1.5B model, runs baseline inference, and prints evaluation metrics.
"""
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from datasets import load_dataset, DatasetDict, ClassLabel
import evaluate
import random
import numpy as np

# Device setup
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Load dataset
label_names = ["negative", "positive"]
num_labels = len(label_names)
dataset = load_dataset("amazon_polarity")

# Cast label to ClassLabel if needed
try:
    if dataset["train"].features["label"].num_classes != num_labels:
        features = dataset["train"].features.copy()
        features["label"] = ClassLabel(num_classes=num_labels, names=label_names)
        dataset = dataset.cast(features)
except AttributeError:
    features = dataset["train"].features.copy()
    features["label"] = ClassLabel(num_classes=num_labels, names=label_names)
    dataset = dataset.cast(features)

# Split dataset
split = dataset["train"].train_test_split(test_size=0.1, seed=42, stratify_by_column="label")
dataset = DatasetDict({
    "train": split["train"],
    "validation": split["test"],
    "test": dataset["test"]
})

# Load model and tokenizer
model_name = "Qwen/Qwen2-1.5B"
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
tokenizer.padding_side = "left"
model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=num_labels,
    trust_remote_code=True,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    ignore_mismatched_sizes=True
)
model.config.pad_token_id = tokenizer.pad_token_id
model.to(device)

# Tokenize test set
from torch.utils.data import DataLoader
def tokenize_function(examples):
    return tokenizer(examples["content"], padding="max_length", truncation=True, max_length=128)
test_subset = dataset["test"].shuffle(seed=42).select(range(10000))
tokenized_test = test_subset.map(tokenize_function, batched=True)
tokenized_test = tokenized_test.rename_column("label", "labels")
tokenized_test.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
test_loader = DataLoader(tokenized_test, batch_size=16, shuffle=False)

# Baseline inference
model.eval()
predictions = []
true_labels = []
with torch.no_grad():
    for batch in test_loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"]
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        preds = torch.argmax(logits, dim=-1).cpu().numpy()
        predictions.extend(preds)
        true_labels.extend(labels.numpy())

# Metrics
accuracy = evaluate.load("accuracy").compute(predictions=predictions, references=true_labels)["accuracy"]
precision = evaluate.load("precision").compute(predictions=predictions, references=true_labels, average="weighted")["precision"]
recall = evaluate.load("recall").compute(predictions=predictions, references=true_labels, average="weighted")["recall"]
f1 = evaluate.load("f1").compute(predictions=predictions, references=true_labels, average="weighted")["f1"]

# Print sample predictions
print("\nSample Predictions vs Ground Truth:")
num_samples = 5
indices = random.sample(range(len(test_subset)), num_samples)
for i in indices:
    text = test_subset[i]["content"][:100] + "..."
    true_intent = label_names[true_labels[i]]
    pred_intent = label_names[predictions[i]]
    print(f"Text: {text}")
    print(f"True Sentiment: {true_intent}")
    print(f"Predicted Sentiment: {pred_intent}")
    print("---")

print("\nBaseline Evaluation Metrics:")
print(f"Accuracy: {accuracy:.4f}")
print(f"Precision (weighted): {precision:.4f}")
print(f"Recall (weighted): {recall:.4f}")
print(f"F1 (weighted): {f1:.4f}")
