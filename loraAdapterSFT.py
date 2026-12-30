import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, EarlyStoppingCallback, AutoTokenizer, AutoConfig, TrainingArguments
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig
import json

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

model_name = "ai-forever/rugpt3small_based_on_gpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token


tokenizer.chat_template = (
    "{% for message in messages %}"
    "{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{'<|im_start|>assistant\n'}}{% endif %}"
)

# 1. Сначала загружаем и обновляем конфигурацию
config = AutoConfig.from_pretrained(model_name)
config.pad_token_id = tokenizer.pad_token_id

# 2. Передаем готовый config в модель (предупреждение исчезнет)
base_model = AutoModelForCausalLM.from_pretrained(
    model_name,
    config=config,
)


# 2. Настраиваем LoRA именно для классификации (TaskType.SEQ_CLS)
lora_config = LoraConfig(
    task_type="CAUSAL_LM",
    r=16,
    lora_alpha=32,
    target_modules=["c_attn", "c_proj", "c_fc"],
    lora_dropout=0.05,
)
model = get_peft_model(base_model, lora_config)
model.print_trainable_parameters() # покажет минимальный процент обучаемых весов


with open("datasetSFT.json", "r", encoding="utf-8") as f:
    trained_data = json.load(f)

trained_dataset = Dataset.from_list(trained_data)


with open("valDatasetSFT.json", "r", encoding="utf-8") as f:
    val_data = json.load(f)

val_dataset = Dataset.from_list(val_data)




# 1. Сжимаем логиты на GPU/CPU до номеров предсказанных токенов, чтобы не кончилась RAM
def preprocess_logits_for_metrics(logits, labels):
    if isinstance(logits, tuple):
        logits = logits[0]
    return logits.argmax(dim=-1)



# 2. Считаем Accuracy и F1 по угаданным токенам со сдвигом на 1
def compute_metrics(eval_pred):
    preds, labels = eval_pred
    
    # Сдвигаем: предсказание [0..-2] сравниваем с реальным токеном [1..-1]
    shift_preds = preds[:, :-1].reshape(-1)
    shift_labels = labels[:, 1:].reshape(-1)
    
    # Игнорируем паддинг и маскированные токены (-100)
    mask = shift_labels != -100
    valid_preds = shift_preds[mask]
    valid_labels = shift_labels[mask]
    
    acc = accuracy_score(valid_labels, valid_preds)
    # Для словаря из 50k токенов используется weighted или micro (macro будет близок к 0 из-за редких слов)
    f1 = f1_score(valid_labels, valid_preds, average="weighted")
    
    return {
        "token_accuracy": round(acc, 4),
        "token_f1": round(f1, 4),
    }


trainer = SFTTrainer(
    model=model,
    args=TrainingArguments(
        output_dir="./results_lora_sft",
        num_train_epochs=6,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=2,
        per_device_eval_batch_size=2,
        learning_rate=3e-4, # для LoRA шаг обучения ставим выше
        logging_steps=10,
        eval_strategy="epoch",             # Проверять eval_dataset в конце каждой эпохи
        save_strategy="epoch",             # Сохранять чекпоинт в конце каждой эпохи
        optim="adamw_torch_fused",
        load_best_model_at_end=True,       # Автоматически откатиться к эпохе с лучшим eval_loss
        metric_for_best_model="eval_loss", # По какому показателю выбирать лучшую модель
        greater_is_better=False,
        use_cpu=True,
    ),
    train_dataset=trained_dataset,
    eval_dataset=val_dataset,
    processing_class=tokenizer,
    compute_metrics=compute_metrics,
    preprocess_logits_for_metrics=preprocess_logits_for_metrics,
    callbacks=[
        EarlyStoppingCallback(
            early_stopping_patience=3,      # Ждём 3 эпохи без улучшений перед остановкой
            early_stopping_threshold=0.005  # Считаем улучшением падение loss минимум на 0.005
        )
    ],
)

print("Обучаем LoRA-адаптер для SFT...")
trainer.train()

# Сохраняем ТОЛЬКО легкий адаптер (~2-3 МБ) и новую голову score
model.save_pretrained("./rugpt3_lora_sft")
tokenizer.save_pretrained("./rugpt3_lora_sft")
print("Готово! Адаптер сохранен в ./rugpt3_lora_sft")