# Arabic AI Education Assistant

**Arabic image captioning and automated answer evaluation, served through a Flask web app.**

![Python](https://img.shields.io/badge/Python-3.11%20|%203.12-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20-orange)
![Flask](https://img.shields.io/badge/Flask-web%20app-lightgrey)

Final project for the Data Science internship.

---

## Table of contents
1. [Overview](#1-overview)
2. [Demo](#2-demo)
3. [How it works](#3-how-it-works)
4. [Results](#4-results)
5. [Project structure](#5-project-structure)
6. [Setup and installation](#6-setup-and-installation)
7. [Usage](#7-usage)
8. [Limitations](#8-limitations)
9. [Future work](#9-future-work)
10. [Tech stack and references](#10-tech-stack-and-references)

---

## 1. Overview
This project simulates an Arabic EdTech tool. A single web application provides two features:

| Feature | Input | Output |
|---|---|---|
| **Image captioning** | An image | A caption in Arabic (with the English caption it came from) |
| **Answer evaluation** | Arabic question, teacher's reference answer, student's answer | A score out of 10 with short feedback, based on semantic similarity |

It brings together ANN (dense layers), CNN (ResNet50), RNN/LSTM (caption decoder), Computer Vision and NLP.

## 2. Demo

| Image captioning | Answer evaluation |
|---|---|
| <img src="screenshots/caption1.png" width="400"><br><img src="screenshots/caption2.png" width="400"> | <img src="screenshots/grading1.png" width="400"><br><img src="screenshots/grading2.png" width="400"> |

*More screenshots are available in the [`screenshots/`](screenshots/) folder.*
## 3. How it works

### Module 1: Arabic image captioning
```
Image --> ResNet50 (CNN encoder) --> 2048-d feature vector ----+
                                                               +--> Dense --> Softmax --> next word
Caption so far --> Embedding --> LSTM --------------------------+

English caption --> Helsinki-NLP/opus-mt-en-ar --> Arabic caption
```

| Component | Details |
|---|---|
| Dataset | Flickr8k: 8,091 images with about 5 English captions each |
| Split | 7,281 training and 810 validation images |
| Encoder | Pretrained ResNet50 (ImageNet), used as a fixed feature extractor |
| Decoder | Embedding (300) and LSTM (512), merged with image features, then Dense and Softmax |
| Vocabulary | 8,781 words; maximum caption length 37 |
| Training | Adam, early stopping, learning-rate reduction, best checkpoint saved |
| Decoding | Beam search (width 3) |
| Translation | Pretrained `Helsinki-NLP/opus-mt-en-ar` |

The model is trained on English captions (the practical approach recommended for the project) and the output is translated into Arabic.

### Module 2: Automated answer evaluation
```
Reference + Student answer --> Arabic normalization --> Tokenization
   --> Sentence embeddings --> Cosine similarity --> Score (x 10) + feedback
```

- **Normalization:** removes diacritics and tatweel; unifies alef, ya, ta marbuta and hamza forms; removes punctuation. Digits are kept so numeric answers still count.
- **Vectorization:** `paraphrase-multilingual-MiniLM-L12-v2` sentence embeddings.
- **Score:** cosine similarity clipped to the range 0 to 1, then multiplied by 10.
- **Baseline:** a TF-IDF version was built first and is used for comparison below.

## 4. Results

### Captioning: BLEU on validation images
| Decoding | BLEU-1 | BLEU-2 |
|---|---|---|
| Greedy | 0.561 | 0.381 |
| Beam search (width 3) | **0.593** | **0.410** |

### Answer evaluation: TF-IDF vs embeddings
Reference answer: *تقوم النباتات بعملية البناء الضوئي لصنع غذائها باستخدام ضوء الشمس.*
(English: *Plants carry out photosynthesis to make their food using sunlight.*)

| Student answer | English meaning | Type | TF-IDF | Embeddings |
|---|---|---|---|---|
| النباتات تستخدم البناء الضوئي لصنع غذائها من ضوء الشمس. | Plants use photosynthesis to make their food from sunlight. | Paraphrase | 4.4 | 9.8 |
| النباتات تحتاج إلى الماء والضوء. | Plants need water and light. | Partly correct | 0.4 | 7.2 |
| الرياضة مهمة لصحة الإنسان. | Exercise is important for human health. | Unrelated | 0.0 | 0.1 |

TF-IDF compares exact words, so it under-scores a correct answer written in different words. Embeddings compare meaning, so they are used for the final grading.

## 5. Project structure
```
arabic-ai-education-assistant/
├── app.py                               # Flask application
├── requirements.txt                     # Python dependencies
├── arabic-ai-education-assistant.ipynb  # Training, evaluation and experiments
├── tokenizer.pkl                        # Fitted caption tokenizer
├── caption_model_v2.keras               # Trained caption model (download, see below)
├── screenshots/                         # App screenshots
└── README.md
```

## 6. Setup and installation

**Requirements:** Python 3.11 or 3.12 and an internet connection on the first run, because the pretrained ResNet50, translation and embedding models are downloaded automatically.

**1. Clone the repository**
```bash
git clone https://github.com/najmaaa04/arabic-ai-education-assistant.git
cd arabic-ai-education-assistant
```

**2. Download the trained model**
The model file is 115 MB, so it is hosted outside the repository:
**[Download caption_model_v2.keras](https://github.com/najmaaa04/arabic-ai-education-assistant/releases/download/v1.0/caption_model_v2.keras)**
Place it in the project folder next to `app.py`. (`tokenizer.pkl` is already included.)

**3. Create a virtual environment and install dependencies**
```bash
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # macOS / Linux
pip install -r requirements.txt
```

**4. Run the app**
```bash
python app.py
```
Open **http://127.0.0.1:5000** in your browser. The first start takes a few minutes while the pretrained models download.

## 7. Usage
1. **Caption an image:** choose a JPG or PNG file and click the caption button. The Arabic caption is shown with the English caption it was translated from.
2. **Grade an answer:** enter the question, the reference answer and the student's answer, then click the evaluation button. You get a score out of 10 and a short comment.

Tip: the caption model works best on everyday scenes similar to Flickr8k (people, dogs, children, sports, beaches).

## 8. Limitations
- Flickr8k is small and focused on people and dogs. Images outside that domain (for example a parrot or an elephant) may receive an unrelated caption, because the words are rare or missing from the model's vocabulary.
- Captions are generated in English and then translated, so translation errors can carry over to the Arabic output.
- BLEU was measured on the validation set that also guided early stopping; there was no separate test set.
- Embedding similarity measures how close two answers are in meaning, but a negated or contradicting answer can still score too high.
- Scores are estimates and should support, not replace, a teacher's judgement.

## 9. Future work
- Train the captioner directly on Arabic captions or on a larger dataset such as Flickr30k or MS-COCO.
- Add an attention mechanism or a transformer decoder.
- Add Arabic sentiment analysis to detect confidence or confusion (optional extension).
- Add keyword or rubric checks to catch contradicting answers.

## 10. Tech stack and references
Python, TensorFlow / Keras, ResNet50, Hugging Face Transformers (MarianMT), Sentence-Transformers, Flask, NumPy, Pillow. Training was done on Kaggle (GPU).

- Dataset: Flickr8k
- Translation model: [Helsinki-NLP/opus-mt-en-ar](https://huggingface.co/Helsinki-NLP/opus-mt-en-ar)
- Embedding model: [paraphrase-multilingual-MiniLM-L12-v2](https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2)
