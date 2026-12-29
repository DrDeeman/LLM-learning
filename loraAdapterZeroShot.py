from transformers import (
    AutoTokenizer,
    AutoConfig,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    pipeline,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import Dataset
import json

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

model_name = "ai-forever/rugpt3small_based_on_gpt2"
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

# 1. Сначала загружаем и обновляем конфигурацию
config = AutoConfig.from_pretrained(model_name)
config.num_labels = 3
config.id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}
config.label2id = {"contradiction": 0, "entailment": 1, "neutral": 2}
config.pad_token_id = tokenizer.pad_token_id

# 3. Создаём коллатор для динамического выравнивания батчей
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

# 2. Передаем готовый config в модель (предупреждение исчезнет)
base_model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    config=config,
)
# 2. Настраиваем LoRA именно для классификации (TaskType.SEQ_CLS)
lora_config = LoraConfig(
    task_type=TaskType.SEQ_CLS,  # ВАЖНО: указывает, что голова score.weight тоже должна обучаться!
    r=16,
    lora_alpha=16,
    target_modules=["c_attn"],
    lora_dropout=0.05,
)
model = get_peft_model(base_model, lora_config)
model.print_trainable_parameters() # покажет минимальный процент обучаемых весов

# 3. Учебный NLI-датасет (пары: текст + гипотеза)

with open("dataset1.json", "r", encoding="utf-8") as f:
    trained_data = json.load(f)

trained_dataset = Dataset.from_dict(trained_data)


with open("val_dataset1.json", "r", encoding="utf-8") as f:
    val_data = json.load(f)

val_dataset = Dataset.from_dict(val_data)

def tokenize_fn(examples):
    return tokenizer(
        examples["premise"],
        examples["hypothesis"],
        truncation=True,
       # padding="max_length",
       # max_length=64,
    )

tokenized_dataset = trained_dataset.map(tokenize_fn, batched=True)
tokenized_val_dataset = val_dataset.map(tokenize_fn, batched=True)


# 1. Функция, которую Trainer будет вызывать в конце каждой эпохи на val_dataset
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    # Превращаем сырые логиты модели в номера предсказанных классов (0, 1 или 2)
    predictions = np.argmax(logits, axis=-1)
    
    acc = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions, average="macro")
    
    return {
        "accuracy": acc,
        "f1_macro": f1,
    }


trainer = Trainer(
    model=model,
    args=TrainingArguments(
        output_dir="./results_lora_nli",
        num_train_epochs=9,
        per_device_train_batch_size=10,
        learning_rate=3e-4, # для LoRA шаг обучения ставим выше
        logging_steps=10,
        eval_strategy="epoch",             # Проверять eval_dataset в конце каждой эпохи
        save_strategy="epoch",             # Сохранять чекпоинт в конце каждой эпохи
        load_best_model_at_end=True,       # Автоматически откатиться к эпохе с лучшим eval_loss
        metric_for_best_model="eval_loss", # По какому показателю выбирать лучшую модель
        greater_is_better=false,
        use_cpu=True,
    ),
    train_dataset=tokenized_dataset,
    eval_dataset=tokenized_val_dataset,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
    callbacks=[
        EarlyStoppingCallback(
            early_stopping_patience=3,      # Ждём 3 эпохи без улучшений перед остановкой
            early_stopping_threshold=0.005  # Считаем улучшением падение loss минимум на 0.005
        )
    ],
)

print("Обучаем LoRA-адаптер для zero-shot...")
trainer.train()

# Сохраняем ТОЛЬКО легкий адаптер (~2-3 МБ) и новую голову score
model.save_pretrained("./rugpt3_lora_nli")
tokenizer.save_pretrained("./rugpt3_lora_nli")
print("Готово! Адаптер сохранен в ./rugpt3_lora_nli")