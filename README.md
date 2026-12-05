# Amharic News Classifier 🇪🇹

Topic classification for **Amharic** news articles (e.g. sports, business, politics, local, international, entertainment).

Amharic is a low-resource language written in the Ge'ez (Ethiopic) script with rich morphology, so this project focuses on two things that matter a lot for it:

1. **Script normalization** - homophone characters (ሀ/ሐ/ኀ, ሰ/ሠ, አ/ዐ, ጸ/ፀ) are mapped to one form, and Ethiopic punctuation (።, ፣, ፤ ...) is stripped.
2. **Character n-grams** - TF-IDF over 2-5 character windows captures prefixes and suffixes that word-level features miss.

The classifier is a linear SVM over combined char + word TF-IDF features: fast, strong, and a good baseline before fine-tuning transformer models.

## Usage
```bash
pip install -r requirements.txt

# train on any CSV with a text column and a label column
python train.py amharic_news.csv --text-col article --label-col category

# predict
python predict.py "<Amharic news text>"
```

## Dataset
Works with the public *Amharic News Text Classification Dataset* (Azime & Mohammed, 2021) or your own labelled data.

## Roadmap
- [ ] Compare with fine-tuned multilingual transformers (XLM-R, AfroXLMR)
- [ ] Add sentiment and hate-speech datasets
- [ ] Serve the model with FastAPI
