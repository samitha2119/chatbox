import os
import json
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    Trainer, 
    TrainingArguments, 
    DataCollatorForLanguageModeling
)

class ChatDataset(Dataset):
    """
    Custom PyTorch Dataset for conversational pairs formatted for DialoGPT fine-tuning.
    Formats training text as: <Prompt> <EOS> <Response> <EOS>
    """
    def __init__(self, dataset_path, tokenizer, max_length=128):
        self.examples = []
        
        if not os.path.exists(dataset_path):
            raise FileNotFoundError(f"Dataset file not found at {dataset_path}")
            
        with open(dataset_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        print(f"Loading {len(data)} training pairs from {dataset_path}...")
        
        for item in data:
            prompt = item.get("prompt", "").strip()
            response = item.get("response", "").strip()
            
            if not prompt or not response:
                continue
                
            # Formatting for Causal LM (DialoGPT style)
            text = f"{prompt}{tokenizer.eos_token}{response}{tokenizer.eos_token}"
            
            encodings = tokenizer(
                text, 
                truncation=True, 
                max_length=max_length, 
                padding="max_length"
            )
            
            input_ids = encodings['input_ids']
            attention_mask = encodings['attention_mask']
            
            # Mask pad tokens in labels so loss is not computed on them
            labels = list(input_ids)
            for idx, token_id in enumerate(input_ids):
                if token_id == tokenizer.pad_token_id:
                    labels[idx] = -100  # -100 is the PyTorch cross-entropy ignore index
                    
            self.examples.append({
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long)
            })

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


def run_training(model_name: str = "microsoft/DialoGPT-small", dataset_path: str = "dataset.json", output_dir: str = "./fine_tuned_model"):
    """
    Sets up tokenizer/model, prepares dataset, defines Trainer, and executes fine-tuning.
    """
    print("Initializing fine-tuning pipeline...")
    
    # Check if GPU is available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device.upper()}")
    
    # Load tokenizer and base model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.to(device)
    
    # Prepare dataset
    dataset = ChatDataset(dataset_path, tokenizer)
    
    # Define training arguments
    # Optimized for speed and local training on consumer hardware
    training_args = TrainingArguments(
        output_dir="./training_results",
        overwrite_output_dir=True,
        num_train_epochs=5,
        per_device_train_batch_size=2,
        save_strategy="no",  # Do not save checkpoints to save space, we save the final model
        learning_rate=5e-5,
        weight_decay=0.01,
        logging_steps=2,
        logging_dir="./logs",
        report_to="none",  # Disable wandb/tensorboard logging
        use_cpu=(device == "cpu"),
        no_cuda=(device == "cpu")
    )
    
    # Initialize Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=None  # Our dataset returns collated PyTorch tensors with labels
    )
    
    # Train
    print("Starting training (this might take a few minutes on CPU)...")
    trainer.train()
    
    # Save the fine-tuned model and tokenizer
    print(f"Saving fine-tuned model to: {output_dir}")
    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    print("Fine-tuning completed successfully!")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Fine-tune DialoGPT on a custom dataset.")
    parser.add_argument("--model", type=str, default="microsoft/DialoGPT-small", help="HuggingFace base model")
    parser.add_argument("--dataset", type=str, default="dataset.json", help="Path to json dataset")
    parser.add_argument("--output", type=str, default="./fine_tuned_model", help="Directory to save the fine-tuned model")
    
    args = parser.parse_args()
    run_training(model_name=args.model, dataset_path=args.dataset, output_dir=args.output)
