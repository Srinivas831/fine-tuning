# #  Check GPU
# # !nvidia-smi

# from huggingface_hub import notebook_login
# notebook_login()



# # Install required libraries
# !pip install -q -U transformers datasets evaluate torch scikit-learn

# import torch
# from transformers import AutoTokenizer, AutoModelForSequenceClassification
# from datasets import load_dataset, DatasetDict, ClassLabel
# import evaluate
# import numpy as np
# import random

# # Device setup
# device = "cuda" if torch.cuda.is_available() else "cpu"
# print(f"Using device: {device}")

# # Step 1: Dataset Loading
# try:
#     dataset = load_dataset("amazon_polarity")
#     print("Amazon Polarity dataset loaded directly.")
# except Exception as e:
#     print(f"Direct load failed: {e}. Please check dataset availability or try alternative loading methods.")
#     raise  # Stop execution if loading fails

# # Define label names
# label_names = ["negative", "positive"]  # Amazon Polarity is binary: 0 (negative), 1 (positive)
# num_labels = len(label_names)
# print(f"Number of intents: {num_labels}")

# # Cast label to ClassLabel if needed
# try:
#     if dataset["train"].features["label"].num_classes != num_labels:
#         features = dataset["train"].features.copy()
#         features["label"] = ClassLabel(num_classes=num_labels, names=label_names)
#         dataset = dataset.cast(features)
# except AttributeError:
#     features = dataset["train"].features.copy()
#     features["label"] = ClassLabel(num_classes=num_labels, names=label_names)
#     dataset = dataset.cast(features)

# # Step 2: Split dataset into train/validation/test
# # Amazon Polarity has train (3.6M) and test (400K); split train into train/validation (90/10)
# split = dataset["train"].train_test_split(test_size=0.1, seed=42, stratify_by_column="label")
# dataset = DatasetDict({
#     "train": split["train"],
#     "validation": split["test"],
#     "test": dataset["test"]
# })
# print(dataset)

# # Step 3: Model Loading (Qwen2-1.5B, ~1.5B parameters, close to 1B)
# model_name = "Qwen/Qwen2-1.5B"
# tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

# # Set padding token and side
# if tokenizer.pad_token is None:
#     tokenizer.pad_token = tokenizer.eos_token
# tokenizer.padding_side = "left"  # For causal LM in classification

# model = AutoModelForSequenceClassification.from_pretrained(
#     model_name,
#     num_labels=num_labels,
#     trust_remote_code=True,
#     torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
#     ignore_mismatched_sizes=True
# )
# model.config.pad_token_id = tokenizer.pad_token_id
# model.to(device)
# print("Model loaded.")

# # Step 4: Tokenize the test dataset
# def tokenize_function(examples):
#     # Use 'content' field for Amazon Polarity
#     return tokenizer(examples["content"], padding="max_length", truncation=True, max_length=128)

# # Subsample test set for faster baseline inference (optional, as test set is large)
# test_subset = dataset["test"].shuffle(seed=42).select(range(10000))  # Use 10K samples
# tokenized_test = test_subset.map(tokenize_function, batched=True)
# tokenized_test = tokenized_test.rename_column("label", "labels")
# tokenized_test.set_format("torch", columns=["input_ids", "attention_mask", "labels"])

# # Step 5: Baseline Inference
# from torch.utils.data import DataLoader

# test_loader = DataLoader(
#     tokenized_test,
#     batch_size=16,
#     shuffle=False
# )

# model.eval()
# predictions = []
# true_labels = []

# with torch.no_grad():
#     for batch in test_loader:
#         input_ids = batch["input_ids"].to(device)
#         attention_mask = batch["attention_mask"].to(device)
#         labels = batch["labels"]

#         outputs = model(input_ids=input_ids, attention_mask=attention_mask)
#         logits = outputs.logits
#         preds = torch.argmax(logits, dim=-1).cpu().numpy()

#         predictions.extend(preds)
#         true_labels.extend(labels.numpy())

# # Step 6: Compute Metrics
# accuracy = evaluate.load("accuracy").compute(predictions=predictions, references=true_labels)["accuracy"]
# precision = evaluate.load("precision").compute(predictions=predictions, references=true_labels, average="weighted")["precision"]
# recall = evaluate.load("recall").compute(predictions=predictions, references=true_labels, average="weighted")["recall"]
# f1 = evaluate.load("f1").compute(predictions=predictions, references=true_labels, average="weighted")["f1"]

# # Step 7: Output
# # Print sample predictions vs ground truth
# print("\nSample Predictions vs Ground Truth:")
# num_samples = 5
# indices = random.sample(range(len(test_subset)), num_samples)
# for i in indices:
#     text = test_subset[i]["content"][:100] + "..."  # Truncate for readability
#     true_intent = label_names[true_labels[i]]
#     pred_intent = label_names[predictions[i]]
#     print(f"Text: {text}")
#     print(f"True Sentiment: {true_intent}")
#     print(f"Predicted Sentiment: {pred_intent}")
#     print("---")

# # Print evaluation metrics
# print("\nBaseline Evaluation Metrics:")
# print(f"Accuracy: {accuracy:.4f}")
# print(f"Precision (weighted): {precision:.4f}")
# print(f"Recall (weighted): {recall:.4f}")
# print(f"F1 (weighted): {f1:.4f}")




# # training pahse

# # !pip install peft transformers accelerate bitsandbytes -q

# # Import libraries and prepare LoRA config

# from datasets import load_dataset

# print("🔹 Loading Amazon Polarity dataset...")
# dataset = load_dataset("amazon_polarity")
# print("✅ Dataset loaded successfully!")
# print(dataset)




# # Cell 2 — Tokenizer + Preprocessing

# from transformers import AutoTokenizer

# model_name = "Qwen/Qwen2-1.5B"

# print(f"🔹 Loading tokenizer for {model_name}...")
# tokenizer = AutoTokenizer.from_pretrained(model_name)
# print("✅ Tokenizer loaded!")

# # Take subset for faster tokenization
# small_train = dataset["train"].shuffle(seed=42).select(range(2000))   # 2k rows
# small_test = dataset["test"].shuffle(seed=42).select(range(500))     # 500 rows
# small_dataset = {"train": small_train, "test": small_test}

# # Preprocess function
# def preprocess_function(examples):
#     result = tokenizer(
#         examples["content"], 
#         truncation=True, 
#         padding="max_length", 
#         max_length=128
#     )
#     result["labels"] = examples["label"]   # ✅ Add labels for Trainer
#     return result

# print("🔹 Tokenizing small dataset...")
# encoded_dataset = {
#     "train": small_train.map(preprocess_function, batched=True),
#     "test": small_test.map(preprocess_function, batched=True)
# }
# print("✅ Small dataset tokenized!")
# print(encoded_dataset)
# print(encoded_dataset["train"][0])  # 👀 check sample row





# # Cell 3 — Load Model + LoRA Config
# from transformers import AutoModelForSequenceClassification, BitsAndBytesConfig
# from peft import get_peft_model, LoraConfig, TaskType

# # Quantization config
# bnb_config = BitsAndBytesConfig(
#     load_in_4bit=True,             # can use 4-bit or 8-bit
#     bnb_4bit_use_double_quant=True,
#     bnb_4bit_quant_type="nf4",     # normal float 4
#     bnb_4bit_compute_dtype="float16"
# )

# print(f"🔹 Loading model {model_name} for sequence classification...")
# model = AutoModelForSequenceClassification.from_pretrained(
#     model_name,
#     num_labels=2,
#     device_map="auto",
#     quantization_config=bnb_config   # ✅ instead of load_in_8bit
# )
# print("✅ Model loaded!")

# # LoRA config
# print("🔹 Applying LoRA configuration...")
# lora_config = LoraConfig(
#     task_type=TaskType.SEQ_CLS,
#     r=8,
#     lora_alpha=32,
#     lora_dropout=0.1,
#     target_modules=["q_proj", "v_proj"]  # or extend to ["q_proj","k_proj","v_proj","o_proj"]
# )

# model = get_peft_model(model, lora_config)
# print("✅ LoRA applied successfully!")

# # Set the model's padding token ID
# model.config.pad_token_id = tokenizer.pad_token_id
# print(f"✅ Model pad_token_id set to: {model.config.pad_token_id}")





# # Cell 4.1 — Data Collator
# from transformers import DataCollatorWithPadding

# # Define a data collator to handle padding
# data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# print("✅ Data collator initialized!")






# # Cell 4 — Training Setup

# from transformers import TrainingArguments, Trainer
# import evaluate

# # Load a metric (accuracy for binary classification)
# accuracy = evaluate.load("accuracy")

# def compute_metrics(eval_pred):
#     logits, labels = eval_pred
#     preds = logits.argmax(-1)
#     return accuracy.compute(predictions=preds, references=labels)

# print("🔹 Setting up training arguments...")

# training_args = TrainingArguments(
#     output_dir="./results",
#     eval_strategy="steps",
#     eval_steps=50,         # evaluate every 50 steps
#     save_strategy="no",    # don't save checkpoints (for testing)
#     learning_rate=2e-4,
#     per_device_train_batch_size=4,
#     per_device_eval_batch_size=4,
#     num_train_epochs=1,    
#     logging_steps=10,
#     report_to="none"       # no wandb
# )

# print("✅ Training arguments ready!")

# # Trainer
# print("🔹 Initializing Trainer...")

# # Remove the original text columns from the dataset before passing to the Trainer
# train_dataset_for_trainer = encoded_dataset["train"].remove_columns(["label", "title", "content"])
# eval_dataset_for_trainer = encoded_dataset["test"].remove_columns(["label", "title", "content"])

# # Define a data collator to handle padding
# data_collator = DataCollatorWithPadding(tokenizer=tokenizer)


# trainer = Trainer(
#     model=model,
#     args=training_args,
#     train_dataset=train_dataset_for_trainer,   # Use the dataset without original text columns
#     eval_dataset=eval_dataset_for_trainer,     # Use the dataset without original text columns
#     compute_metrics=compute_metrics,
#     data_collator=data_collator # Pass the data collator to the Trainer
# )

# print("✅ Trainer ready!")


# print("🚀 Starting training...")
# trainer.train()
# print("✅ Training finished!")




# # Test the fine-tuned model with samples from the test dataset

# import random
# import torch

# # Device setup (re-defining device for this cell)
# device = "cuda" if torch.cuda.is_available() else "cpu"

# # Define label names (re-defining for this cell)
# label_names = ["negative", "positive"]

# print("🔹 Testing the fine-tuned model with samples from the test dataset...")

# # Select a few random samples from the evaluation dataset
# num_samples = 15
# # Ensure we don't select more samples than available in the dataset
# num_samples = min(num_samples, len(eval_dataset_for_trainer))
# random_indices = random.sample(range(len(eval_dataset_for_trainer)), num_samples)

# sample_texts = []
# sample_true_labels = []
# sample_input_ids = []
# sample_attention_masks = []

# # Extract relevant data for the selected samples directly from encoded_dataset["test"]
# for i in random_indices:
#     sample = encoded_dataset["test"][i]

#     sample_texts.append(sample["content"])
#     sample_true_labels.append(sample["label"]) # Use original 'label' before it was renamed to 'labels'
#     sample_input_ids.append(sample["input_ids"])
#     sample_attention_masks.append(sample["attention_mask"])

# # Convert lists to tensors and move to device
# input_ids = torch.tensor(sample_input_ids).to(device)
# attention_mask = torch.tensor(sample_attention_masks).to(device)

# # Put the model in evaluation mode
# model.eval()

# predictions = []

# # Perform inference
# with torch.no_grad():
#     outputs = model(input_ids=input_ids, attention_mask=attention_mask)
#     logits = outputs.logits
#     # Get the predicted class (the one with the highest logit)
#     preds = torch.argmax(logits, dim=-1).cpu().numpy()
#     predictions.extend(preds)

# # Map predictions back to label names
# predicted_sentiments = [label_names[pred] for pred in predictions]
# true_sentiments = [label_names[label] for label in sample_true_labels]


# # Print the results
# print("\nSample Test Results from Dataset:")
# for text, true_sentiment, predicted_sentiment in zip(sample_texts, true_sentiments, predicted_sentiments):
#     # Truncate text for better readability
#     truncated_text = text[:150] + "..." if len(text) > 150 else text
#     print(f"Text: {truncated_text}")
#     print(f"True Sentiment: {true_sentiment}")
#     print(f"Predicted Sentiment: {predicted_sentiment}")
#     print("---")
