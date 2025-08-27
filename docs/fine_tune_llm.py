import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model

model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"  # Uses small LLM recommended for edge/mobile
tokenizer = AutoTokenizer.from_pretrained(model_name)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

texts = [
    "User: Hello\nAssistant: Hi! How can I help you today?",
    "User: What's 2+2?\nAssistant: 4.",
    "User: Optimize edge LLMs for Ennovation.\nAssistant: Apply LoRA adapters and quantized weights."
]
train_dataset = Dataset.from_dict({"text": texts})

def tokenize_fn(batch):
    return tokenizer(batch["text"], truncation=True, max_length=256)

tokenized = train_dataset.map(tokenize_fn, batched=True, remove_columns=["text"])

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    low_cpu_mem_usage=True,
    device_map="auto"
)

peft_config = LoraConfig(
    r=4,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, peft_config)

data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

training_args = TrainingArguments(
    output_dir="./ennovation_output/",
    per_device_train_batch_size=1,        # Enables low RAM usage
    gradient_checkpointing=True,
    num_train_epochs=1,
    save_steps=10,
    logging_steps=5,
    fp16=torch.cuda.is_available(),
)

trainer = Trainer(
    
    model=model,
    args=training_args,
    train_dataset=tokenized,
    tokenizer=tokenizer,
    data_collator=data_collator,
)
trainer.train()

model.save_pretrained("./ennovation_output/adapters/")
tokenizer.save_pretrained("./ennovation_output/adapters/")

inputs = tokenizer("Personalized prompt for Ennovation", return_tensors="pt").to(model.device)
outputs = model.generate(**inputs, max_new_tokens=40)
print(tokenizer.decode(outputs, skip_special_tokens=True))
