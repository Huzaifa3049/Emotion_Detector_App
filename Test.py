import numpy as np
import torch
import numpy
import pandas
import os
import zipfile

from torch.utils.data import DataLoader
""""


zip_path = r"C:\Users\user\Documents\Downloads\archive (1).zip"
extract_path = "data"  # target folder for unzipped content

if not os.path.exists(extract_path):
     os.makedirs(extract_path)
     with zipfile.ZipFile(zip_path, 'r') as zip_ref:
      zip_ref.extractall(extract_path)

print("✅ Dataset unzipped successfully!")

label2id = {
    "sadness": 0,
    "joy": 1,
    "love": 2,
    "anger": 3,
    "fear": 4,
    "surprise": 5
}

id2label = {v: k for k, v in label2id.items()}

def load_data(file_path):
    texts = []
    labels = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            if ';' not in line:
                continue
            text, label = line.strip().split(';')
            texts.append(text)
            labels.append(label2id[label.strip()])
    return texts, labels



train_texts, train_labels = load_data("data/train.txt")
val_texts, val_labels = load_data('data/val.txt')
test_texts, test_labels = load_data('data/test.txt')
print(len(train_texts), len(val_texts), len(test_texts))

from transformers import BertTokenizer
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

# Tokenize all datasets
train_encodings = tokenizer(train_texts, truncation=True, padding=True, max_length=128)
val_encodings = tokenizer(val_texts, truncation=True, padding=True, max_length=128)
test_encodings = tokenizer(test_texts, truncation=True, padding=True, max_length=128)

print(len(train_encodings), len(val_encodings), len(test_encodings))


class EmotionDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        return {
            'input_ids': torch.tensor(self.encodings['input_ids'][idx]),
            'attention_mask': torch.tensor(self.encodings['attention_mask'][idx]),
            'labels': torch.tensor(self.labels[idx])
        }

    def __len__(self):
        return len(self.labels)


train_dataset = EmotionDataset(train_encodings, train_labels)
val_dataset = EmotionDataset(val_encodings, val_labels)
test_dataset = EmotionDataset(test_encodings, test_labels)

def get_test_dataloader():
    test_dataloader = DataLoader(test_dataset, batch_size=32, shuffle=True)
    return test_dataloader


train_dataloader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_dataloader = get_test_dataloader()
val_dataloader = DataLoader(val_dataset, batch_size=32, shuffle=True)




"""

from transformers import BertTokenizer, BertForSequenceClassification
import torch

# Load the model
model = BertForSequenceClassification.from_pretrained("emotion-model/")
tokenizer = BertTokenizer.from_pretrained("emotion-model/")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
model.eval()

label2id = {
    "sadness": 0,
    "joy": 1,
    "love": 2,
    "anger": 3,
    "fear": 4,
    "surprise": 5
}

id2label = {v: k for k, v in label2id.items()}

def predict_function(text):
    inputs = tokenizer(text, return_tensors = "pt")
    with torch.no_grad():
        outputs = model(**inputs)
        predicted_class = torch.softmax(outputs.logits, dim = 1).argmax(dim = 1).item()
        return id2label[predicted_class]


from sklearn.metrics import classification_report

all_preds, all_labels = [], []

""" for batch in test_dataloader:
    inputs = {str(k): v.to(device) for k, v in batch.items() if k != "labels"}

    labels = batch["labels"].to(device)

    with torch.no_grad():
        outputs = model(**inputs)
        preds = torch.softmax(outputs.logits , dim = 1).argmax(dim = 1)

        all_preds.extend(preds.numpy())
        all_labels.extend(labels.numpy())

print(classification_report(all_labels, all_preds)) """

