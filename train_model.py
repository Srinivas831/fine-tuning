# train_model.py
"""
Handles training of Qwen2-1.5B on Amazon Polarity using LoRA and quantization.
"""
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, BitsAndBytesConfig, DataCollatorWithPadding, TrainingArguments, Trainer
from peft import get_peft_model, LoraConfig, TaskType
import evaluate

# Device setup
device = "cuda" if torch.cuda.is_available() else "cpu"

# Load dataset
print("🔹 Loading Amazon Polarity dataset...")
dataset = load_dataset("amazon_polarity")
print("✅ Dataset loaded successfully!")

# Tokenizer
model_name = "Qwen/Qwen2-1.5B"
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Subset for fast training
tiny_train = dataset["train"].shuffle(seed=42).select(range(2000))
tiny_test = dataset["test"].shuffle(seed=42).select(range(500))
encoded_dataset = {
    "train": tiny_train.map(lambda x: tokenizer(x["content"], truncation=True, padding="max_length", max_length=128, return_tensors=None) | {"labels": x["label"]}, batched=True),
    "test": tiny_test.map(lambda x: tokenizer(x["content"], truncation=True, padding="max_length", max_length=128, return_tensors=None) | {"labels": x["label"]}, batched=True)
}

# Quantization config
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype="float16"
)

# Load model
model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2,
    device_map="auto",
    quantization_config=bnb_config
)

# LoRA config
lora_config = LoraConfig(
    task_type=TaskType.SEQ_CLS,
    r=8,
    lora_alpha=32,
    lora_dropout=0.1,
    target_modules=["q_proj", "v_proj"]
)
model = get_peft_model(model, lora_config)
model.config.pad_token_id = tokenizer.pad_token_id

# Data collator
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# Training arguments
training_args = TrainingArguments(
    output_dir="./results",
    eval_strategy="steps",
    eval_steps=50,
    save_strategy="no",
    learning_rate=2e-4,
    per_device_train_batch_size=4,
    per_device_eval_batch_size=4,
    num_train_epochs=1,
    logging_steps=10,
    report_to="none"
)

# Remove original text columns
train_dataset_for_trainer = encoded_dataset["train"].remove_columns(["label", "title", "content"])
eval_dataset_for_trainer = encoded_dataset["test"].remove_columns(["label", "title", "content"])

# Metric
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = logits.argmax(-1)
    accuracy = evaluate.load("accuracy")
    return accuracy.compute(predictions=preds, references=labels)

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset_for_trainer,
    eval_dataset=eval_dataset_for_trainer,
    compute_metrics=compute_metrics,
    data_collator=data_collator
)

print("🚀 Starting training...")
trainer.train()
print("✅ Training finished!")

# Save model
model.save_pretrained("./finetuned_model")
tokenizer.save_pretrained("./finetuned_model")
print("✅ Fine-tuned model saved to ./finetuned_model")
