import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline, StoppingCriteria, StoppingCriteriaList
from peft import PeftModel

base_model_name = "ai-forever/rugpt3small_based_on_gpt2"
adapter_path = "./results_lora_sft/checkpoint-152"  # <-- путь к вашему адаптеру

# 1. Загружаем токенизатор
tokenizer = AutoTokenizer.from_pretrained(base_model_name)
tokenizer.pad_token = tokenizer.eos_token

tokenizer.chat_template = (
    "{% for message in messages %}"
    "{{'<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>' + '\n'}}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{'<|im_start|>assistant\n'}}{% endif %}"
)


# 2. Загружаем базовую модель и обязательно прописываем названия 3 классов для pipeline
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_name,
)

generator = pipeline(
    "text-generation",
    model=base_model,
    tokenizer=tokenizer
)



# 3. Задаем вопрос в формате диалога (messages)
messages = [
    {"role": "system", "content": "Ты эксперт по Apache Kafka. Отвечай точно и по делу."},
    {"role": "user", "content": "Зачем в Kafka появился протокол KRaft и что он заменил?"}
]



# 2. Класс мгновенной остановки генерации при появлении стоп-фразы
class StopOnPhrase(StoppingCriteria):
    def __init__(self, stop_phrase, tokenizer):
        # Переводим строку "<|im_end|>" в список ID токенов
        self.stop_ids = tokenizer.encode(stop_phrase, add_special_tokens=False)

    def __call__(self, input_ids, scores, **kwargs):
        # Проверяем, совпадают ли последние сгенерированные токены со стоп-фразой
        if input_ids.shape[1] >= len(self.stop_ids):
            if input_ids[0, -len(self.stop_ids):].tolist() == self.stop_ids:
                return True # Сигнал модели: "Стоп, хватит генерировать!"
        return False

stopping_criteria = StoppingCriteriaList([StopOnPhrase("<|im_end|>", tokenizer)])



# 4. Генерируем ответ
output = generator(
    messages,
    max_new_tokens=256,
    do_sample=False,      # Детерминированный режим (аналог temperature=0)
    repetition_penalty=1.1, # Защита от зацикливания фраз
    stopping_criteria=stopping_criteria
)

print("вывод необученной модели")
print(output[0]["generated_text"][-1]["content"])




model = PeftModel.from_pretrained(base_model, adapter_path)
model = model.merge_and_unload()
model.eval()

generator = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer
)


# 4. Генерируем ответ
output = generator(
    messages,
    max_new_tokens=256,
    do_sample=False,      # Детерминированный режим (аналог temperature=0)
    repetition_penalty=1.1, # Защита от зацикливания фраз
    stopping_criteria=stopping_criteria
)

print("вывод обученной модели")
print(output[0]["generated_text"][-1]["content"])