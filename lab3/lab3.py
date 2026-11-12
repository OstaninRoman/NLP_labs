import torch
from transformers import BertForMaskedLM, BertTokenizer


text = "Дверь [MASK] входом в комнату."
targets = {"перед", "является"}

name = "bert-base-multilingual-uncased"
tokenizer = BertTokenizer.from_pretrained(name)
model = BertForMaskedLM.from_pretrained(name)
model.eval()

inputs = tokenizer(text, return_tensors="pt")
mask_index = (inputs["input_ids"][0] == tokenizer.mask_token_id).nonzero().item()

with torch.no_grad():
    logits = model(**inputs).logits[0, mask_index]
    probabilities = torch.softmax(logits, dim=-1)

scores, token_ids = torch.topk(probabilities, 10)
words = tokenizer.convert_ids_to_tokens(token_ids.tolist())

print(text)
for rank, (word, score) in enumerate(zip(words, scores), start=1):
    print(f"{rank}. {word}: {score:.2%}")

if targets.issubset(words):
    print("Оба заданных слова попали в первую десятку.")
else:
    print("Для этого предложения в первой десятке не все заданные слова.")
