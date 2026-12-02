dataset = [
    ("This movie is a masterpiece!", "Positive"), 
    ("Not worth watching", "Negative"),
    ("Terrific!", "Postitive")
]

from transformers import BertTokenizer

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

max_length = 128
formatted_data = [(f"[CLS] {text} [SEP]", label) for text, label in dataset]
tokenized_data = tokenizer(
    formatted_data,
    padding=True, 
    truncation=True,
    max_length=max_length,
    return_tensors="pt"
)

import torch
from sklearn.preprocessing import LabelEncoder

input_ids = tokenized_data["input_ids"]
attention_mask = tokenized_data["attention_mask"]
labels = [label for _, label in formatted_data]
label_encoder = LabelEncoder()
labels = torch.tensor(label_encoder.fit_transform(labels))

print(input_ids)
print(attention_mask)
print(labels)