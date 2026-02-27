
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
print(predict_function("How are you? I am fine , working out this weekend, but i'll be free in the next one. Anyways I hope you are doing better, i did hear about your illness, but i am sorry i just couldnt catch up."))