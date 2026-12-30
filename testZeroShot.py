import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
from peft import PeftModel

base_model_name = "ai-forever/rugpt3small_based_on_gpt2"
adapter_path = "./results_lora_nli/checkpoint-180"  # <-- путь к вашему адаптеру

# 1. Загружаем токенизатор
tokenizer = AutoTokenizer.from_pretrained(base_model_name)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# 2. Загружаем базовую модель и обязательно прописываем названия 3 классов для pipeline
base_model = AutoModelForSequenceClassification.from_pretrained(
    base_model_name,
    num_labels=3,
    id2label={0: "contradiction", 1: "entailment", 2: "neutral"},
    label2id={"contradiction": 0, "entailment": 1, "neutral": 2},
    pad_token_id=tokenizer.pad_token_id
)

classifier = pipeline(
    "zero-shot-classification",
    model=base_model,
    tokenizer=tokenizer
)

result = classifier(
    "Начиная с Kafka 3.4 необходимость в использовании Zookeeper отпала: для арбитража появился собственный протокол KRaft.",
    candidate_labels=[
        "В Kafka 3.4 протокол KRaft заменил Zookeeper",
        "В Kafka 3.4 Zookeeper по-прежнему обязателен",
        "Протокол KRaft ускоряет репликацию в два раза"
    ],
    hypothesis_template="{}"
)

print(result)

model = PeftModel.from_pretrained(base_model, adapter_path)
model = model.merge_and_unload()

# 4. Передаём готовую модель в привычный pipeline
classifier = pipeline(
    "zero-shot-classification",
    model=model,
    tokenizer=tokenizer
)

# 5. Запускаем классификацию на русском языке (с русским шаблоном гипотезы!)
result = classifier(
    "Начиная с Kafka 3.4 необходимость в использовании Zookeeper отпала: для арбитража появился собственный протокол KRaft.",
    candidate_labels=[
        "В Kafka 3.4 протокол KRaft заменил Zookeeper",
        "В Kafka 3.4 Zookeeper по-прежнему обязателен",
        "Протокол KRaft ускоряет репликацию в два раза"
    ],
    hypothesis_template="{}"
)

print(result)
