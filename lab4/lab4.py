from pathlib import Path
import re

import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer


WORDS = ("кластер", "зубочистка")

MODEL = "ai-forever/ruGPT-3.5-13B"
LOCAL_MODEL = Path(__file__).resolve().parents[1] / "tmp" / "lab4-rugpt13b"
MODEL_NAME = str(LOCAL_MODEL) if LOCAL_MODEL.is_dir() else MODEL

PROMPT = (
    "В серверной заела утопленная кнопка перезагрузки. "
    "Я только что вернулся с обеда и ещё ковырял в зубах. "
    "Этой же палочкой я и починил кнопку. "
    "Вот такая история, в которой встретились вычислительный"
)


def find_words(text):
    found = []
    for word in re.findall(r"\w+", text.lower()):
        if word == WORDS[len(found)]:
            found.append(word)
            if len(found) == len(WORDS):
                break
    return found


def main():
    prompt = PROMPT.strip()

    torch.set_num_threads(min(6, torch.get_num_threads()))

    tokenizer = GPT2Tokenizer.from_pretrained(MODEL_NAME)
    model = GPT2LMHeadModel.from_pretrained(MODEL_NAME)

    model.eval()

    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    prompt_length = inputs["input_ids"].shape[1]
    print(f"Промпт:\n{prompt}", flush=True)

    np.random.seed(42)
    torch.manual_seed(649)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=7,
            do_sample=True,
            temperature=0.7,
            top_k=0,
            top_p=1.0,
        )

    continuation = tokenizer.decode(
        outputs[0, prompt_length:], skip_special_tokens=True, clean_up_tokenization_spaces=False
    ).strip()

    print(f"\nПродолжение:\n{continuation}")

    
    found = find_words(continuation)

    if len(found) == len(WORDS):
        print("Найдены точные слова в нужном порядке:", ", ".join(found))
        return 0

    print("Точные слова кластер и зубочистка в нужном порядке не встретились.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
