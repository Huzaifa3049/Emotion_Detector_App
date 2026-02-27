# Emotion Detector App

This project is a PyTorch-based text emotion detection application that fine-tunes a pre-trained internal Hugging Face `bert-base-uncased` model. It categorizes text into six emotions: **Sadness, Joy, Love, Anger, Fear, and Surprise**.

## Features

- **Data Loading and Processing**: Processes custom datasets and tokenizes input using the `Transformers` library.
- **Model Training**: Fine-tunes a BERT sequence classification model for emotion detection over multiple epochs.
- **Evaluation**: Evaluates the model accuracy on a holdout test set (`Test.py`).
- **Inference Script**: Provides an easy-to-use function in `Temp.py` to classify custom sentences.

## Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Huzaifa3049/Emotion_Detector_App.git
   cd Emotion_Detector_App
   ```

2. **Create a virtual environment & install requirements:**
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # Linux/Mac
   source .venv/bin/activate
   
   pip install torch numpy pandas transformers tqdm
   ```

## Usage

### 1. Download Dataset
This repository does **not** include the core datasets due to their large size.
You will need to download the dataset (from Kaggle, e.g., the `archive.zip` source dataset) and extract the text files (`train.txt`, `val.txt`, `test.txt`) into a directory named `data/` at the root of the project.

### 2. Train the Model
Run `Main.py` to start tokenizing the data and fine-tuning the model. 
```bash
python Main.py
```
This script will produce and save the trained BERT model and its tokenizer into the `emotion-model/` directory. **Note**: These large built model files are not committed to the repository—they must be generated locally via the training script.

### 3. Run Inference
Once the model is trained and saved locally, you can use `Temp.py` to classify arbitrary text snippets:
```bash
python Temp.py
```
You can edit the string inside `predict_function("...")` in `Temp.py` to test different inputs.

### 4. Evaluate
To run full batch evaluations or view standard metrics (such as the classification report), update and run your `Test.py` script.
