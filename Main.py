import numpy as np
import torch
import numpy
import os
import zipfile

from torch.utils.data import DataLoader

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


from transformers import BertForSequenceClassification
model = BertForSequenceClassification.from_pretrained(
    'bert-base-uncased',
    num_labels = len(label2id),
    id2label=id2label,
    label2id=label2id
)

from torch.optim import AdamW

optimizer = AdamW(model.parameters(), lr = 0.00001)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

from tqdm import tqdm
epochs = 4
for epoch in range(epochs):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    loop = tqdm(train_dataloader, desc=f"Training Epoch {epoch+1}")
    for batch in loop:
        inputs, attention_mask,  labels = batch['input_ids'].to(device), batch['attention_mask'].to(device), batch['labels'].to(device)

        outputs = model(inputs, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        logits = outputs.logits

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        preds = torch.argmax(logits, dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

        loop.set_postfix(loss=loss.item())

    acc = correct / total
    print(f"✅ Epoch {epoch + 1} - Loss: {total_loss:.4f} - Accuracy: {acc:.4f}")


def evaluate(model, dataloader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            outputs = model(input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=1)

            correct += (preds == labels).sum().item()
            total += labels.size(0)

    acc = correct / total
    print(f"✅ Evaluation Accuracy: {acc:.4f}")

model.save_pretrained("emotion-model/")
tokenizer.save_pretrained("emotion-model/")
