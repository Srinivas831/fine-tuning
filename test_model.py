# test_model.py
"""
Tests the fine-tuned Qwen2-1.5B model on Amazon Polarity and prints sample results.
"""
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from datasets import load_dataset
import random

# Device setup
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load fine-tuned model and tokenizer
model_name_or_path = "./finetuned_model"
tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
model = AutoModelForSequenceClassification.from_pretrained(model_name_or_path)
model.to(device)

# Load dataset
label_names = ["negative", "positive"]
dataset = load_dataset("amazon_polarity")
small_test = dataset["test"].shuffle(seed=42).select(range(500))

# Tokenize test samples
def preprocess_function(examples):
    result = tokenizer(
        examples["content"],
        truncation=True,
        padding="max_length",
        max_length=128
    )
    result["labels"] = examples["label"]
    return result
encoded_test = small_test.map(preprocess_function, batched=True)
encoded_test.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

# Select random samples for testing
num_samples = 15
num_samples = min(num_samples, len(encoded_test))
random_indices = random.sample(range(len(encoded_test)), num_samples)

sample_texts = []
sample_true_labels = []
sample_input_ids = []
sample_attention_masks = []
for i in random_indices:
    sample = small_test[i]
    sample_texts.append(sample["content"])
    sample_true_labels.append(sample["label"])
    sample_input_ids.append(encoded_test[i]["input_ids"])
    sample_attention_masks.append(encoded_test[i]["attention_mask"])

input_ids = torch.stack(sample_input_ids).to(device)
attention_mask = torch.stack(sample_attention_masks).to(device)

model.eval()
predictions = []
with torch.no_grad():
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits
    preds = torch.argmax(logits, dim=-1).cpu().numpy()
    predictions.extend(preds)

predicted_sentiments = [label_names[pred] for pred in predictions]
true_sentiments = [label_names[label] for label in sample_true_labels]

print("\nSample Test Results from Dataset:")
for text, true_sentiment, predicted_sentiment in zip(sample_texts, true_sentiments, predicted_sentiments):
    truncated_text = text[:150] + "..." if len(text) > 150 else text
    print(f"Text: {truncated_text}")
    print(f"True Sentiment: {true_sentiment}")
    print(f"Predicted Sentiment: {predicted_sentiment}")
    print("---")
