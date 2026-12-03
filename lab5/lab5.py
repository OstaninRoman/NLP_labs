from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList


LOCAL_MODEL = Path(__file__).resolve().parents[1] / "tmp" / "lab4-rugpt13b"
MODEL_NAME = str(LOCAL_MODEL) if LOCAL_MODEL.is_dir() else "ai-forever/ruGPT-3.5-13B"

PROMPT = "Прогноз погоды на завтра:"
BOOSTED_WORDS = ("пельмени", "конфетти", "резиновые утки")
BANNED_WORDS = ("дождь", "дождя", "снег", "снега", "ветер", "ветра")
SEED = 42


class FunnyWeatherLogitsProcessor(LogitsProcessor):
    def __init__(self, tokenizer, prompt_length):
        self.prompt_length = prompt_length
        self.boosted = [
            tuple(tokenizer.encode(" " + word, add_special_tokens=False))
            for word in BOOSTED_WORDS
        ]
        self.banned = {
            tuple(tokenizer.encode(space + form, add_special_tokens=False))
            for word in BANNED_WORDS
            for form in (word, word.capitalize())
            for space in ("", " ")
        }

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        continuations = input_ids[:, self.prompt_length:].tolist()
        for row, continuation in enumerate(continuations):
            tokens = tuple(continuation)
            best_score = scores[row].max()
            starts = set()
            finishes = set()
            for variant in self.boosted:
                length = len(variant)
                if any(
                    tokens[start:start + length] == variant
                    for start in range(len(tokens) - length + 1)
                ):
                    continue

                for size in range(length - 1, 0, -1):
                    if tokens[-size:] == variant[:size]:
                        finishes.add(variant[size])
                        break
                else:
                    if len(tokens) % 7 == 0:
                        starts.add(variant[0])

            scores[row, list(starts)] = best_score + 3
            scores[row, list(finishes)] = best_score + 5
            for *prefix, last_token in self.banned:
                if not prefix or tokens[-len(prefix):] == tuple(prefix):
                    scores[row, last_token] = -torch.inf

        return scores


def select_device():
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    return "cpu"


def main():
    torch.set_num_threads(min(6, torch.get_num_threads()))
    device = select_device()
    print(f"Загружаем модель на {device}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, device_map={"": device})
    model.eval()

    inputs = tokenizer(PROMPT, return_tensors="pt").to(device)
    prompt_length = inputs["input_ids"].shape[1]
    processor = FunnyWeatherLogitsProcessor(tokenizer, prompt_length)

    print(f"Промпт: {PROMPT}", flush=True)
    for label, words in (("Подсвечиваем", BOOSTED_WORDS), ("Подавляем", BANNED_WORDS)):
        print(f"{label}: {', '.join(words)}")

    for label, processors in (
        ("Обычный прогноз", LogitsProcessorList()),
        ("Шуточный прогноз", LogitsProcessorList([processor])),
    ):
        print(f"\n{label}", flush=True)
        torch.manual_seed(SEED)
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=22,
                do_sample=True,
                temperature=0.9,
                logits_processor=processors,
                pad_token_id=tokenizer.eos_token_id,
            )
        text = tokenizer.decode(
            output[0], skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        print(text, flush=True)


if __name__ == "__main__":
    main()
