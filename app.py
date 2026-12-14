
"""
Arabic AI Education Assistant
Module 1: Arabic Image Captioning using CNN + LSTM + Translation
Module 2: Arabic Student Answer Evaluation using Sentence Embeddings

Required files in the same folder:
    caption_model_v2.keras
    tokenizer.pkl

Run:
    python app.py
"""

import io
import re
import pickle
import base64

import numpy as np
import tensorflow as tf

from PIL import Image
from flask import Flask, request, render_template_string

from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.preprocessing.sequence import pad_sequences

from transformers import MarianMTModel, MarianTokenizer
from sentence_transformers import SentenceTransformer, util


# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024


# ============================================================
# 2. LOAD PRETRAINED MODELS
# ============================================================

print("Loading AI models...")

# CNN encoder: ResNet50
print("Loading ResNet50...")
base = ResNet50(weights="imagenet")
cnn = tf.keras.Model(
    inputs=base.input,
    outputs=base.layers[-2].output
)

# LSTM caption decoder
print("Loading caption generation model...")
decoder = tf.keras.models.load_model("caption_model_v2.keras")

# Load tokenizer
print("Loading tokenizer...")
with open("tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

max_len = decoder.inputs[1].shape[1]

# English to Arabic translation model
print("Loading Arabic translation model...")
tr_tok = MarianTokenizer.from_pretrained(
    "Helsinki-NLP/opus-mt-en-ar"
)

tr_model = MarianMTModel.from_pretrained(
    "Helsinki-NLP/opus-mt-en-ar"
)

# Multilingual sentence embedding model
print("Loading sentence embedding model...")
embedder = SentenceTransformer(
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

print("All AI models loaded successfully!")


# ============================================================
# 3. MODULE 1: IMAGE CAPTION GENERATION
# ============================================================

def beam_caption(img, beam=3):

    # Image preprocessing
    x = img.convert("RGB").resize(
        (224, 224),
        Image.Resampling.NEAREST
    )

    x = np.expand_dims(
        np.array(x, dtype="float32"),
        axis=0
    )

    x = preprocess_input(x)

    # Extract image features using ResNet50
    feat = cnn.predict(x, verbose=0)

    start = tokenizer.word_index["startseq"]
    end = tokenizer.word_index["endseq"]

    beams = [([start], 0.0)]

    # Beam search decoding using LSTM
    for _ in range(max_len):

        new = []

        for seq, score in beams:

            if seq[-1] == end:
                new.append((seq, score))
                continue

            sequence = pad_sequences(
                [seq],
                maxlen=max_len
            )

            probs = decoder.predict(
                [feat, sequence],
                verbose=0
            )[0]

            top_words = np.argsort(probs)[-beam:]

            for word in top_words:

                new_seq = seq + [int(word)]

                new_score = score + np.log(
                    probs[word] + 1e-9
                )

                new.append((new_seq, new_score))

        beams = sorted(
            new,
            key=lambda item: item[1],
            reverse=True
        )[:beam]

    # Convert predicted tokens into English caption
    best_sequence = beams[0][0]

    words = [
        tokenizer.index_word.get(i)
        for i in best_sequence[1:]
        if i != end
    ]

    caption = " ".join(
        word for word in words if word
    )

    return caption


# ============================================================
# 4. TRANSLATE ENGLISH CAPTION INTO ARABIC
# ============================================================

def to_arabic(text):

    batch = tr_tok(
        [text],
        return_tensors="pt",
        padding=True
    )

    output = tr_model.generate(
        **batch,
        max_length=64
    )

    arabic_text = tr_tok.decode(
        output[0],
        skip_special_tokens=True
    )

    return arabic_text


# ============================================================
# 5. MODULE 2: ARABIC TEXT PREPROCESSING
# ============================================================

def normalize_arabic(text):

    # Remove Arabic diacritics and tatweel
    text = re.sub(
        r"[\u064B-\u0652\u0640]",
        "",
        text
    )

    # Normalize Arabic characters
    text = re.sub(
        r"[إأآ]",
        "ا",
        text
    )

    text = text.replace("ى", "ي")
    text = text.replace("ة", "ه")
    text = text.replace("ؤ", "و")
    text = text.replace("ئ", "ي")

    # Remove punctuation while keeping numbers
    text = re.sub(
        r"[^\w\s]",
        " ",
        text
    )

    # Remove extra spaces and tokenize
    return " ".join(text.split())


# ============================================================
# 6. MODULE 2: STUDENT ANSWER EVALUATION
# ============================================================

def grade(reference, student):

    ref = normalize_arabic(reference)
    stu = normalize_arabic(student)

    if not ref or not stu:
        return None

    # Generate multilingual sentence embeddings
    vectors = embedder.encode(
        [ref, stu],
        convert_to_tensor=True
    )

    # Calculate cosine similarity
    similarity = util.cos_sim(
        vectors[0],
        vectors[1]
    ).item()

    similarity = max(
        0.0,
        min(1.0, similarity)
    )

    # Convert similarity into marks out of 10
    score = round(similarity * 10, 1)

    # Generate Arabic feedback
    if similarity >= 0.8:

        note = "إجابة ممتازة."

    elif similarity >= 0.5:

        note = "إجابة صحيحة جزئياً وتحتاج إلى مزيد من التفاصيل."

    else:

        note = "التشابه منخفض. راجع المفاهيم الأساسية."

    return {
        "score": score,
        "note": note
    }


# ============================================================
# 7. ENGLISH USER INTERFACE
# ============================================================

PAGE = """
<!DOCTYPE html>

<html lang="en" dir="ltr">

<head>

<meta charset="UTF-8">

<meta name="viewport"
content="width=device-width, initial-scale=1.0">

<title>Arabic AI Education Assistant</title>

<style>

* {
    box-sizing: border-box;
}

body {

    background: #f3f7f6;

    color: #10302b;

    font-family: Arial, Helvetica, sans-serif;

    max-width: 850px;

    margin: auto;

    padding: 25px;

    line-height: 1.7;
}

header {

    text-align: center;

    margin-bottom: 30px;
}

header h1 {

    color: #0b6e5f;

    font-size: 30px;
}

header p {

    color: #64748b;

    font-size: 15px;
}

section {

    background: white;

    padding: 25px;

    margin-bottom: 25px;

    border-radius: 12px;

    border-left: 5px solid #0b6e5f;

    box-shadow: 0 3px 12px rgba(0,0,0,0.06);
}

h2 {

    color: #0b6e5f;

    margin-top: 0;
}

h3 {

    color: #10302b;
}

label {

    display: block;

    font-weight: bold;

    margin-top: 15px;

    margin-bottom: 5px;
}

input, textarea {

    width: 100%;

    padding: 12px;

    border: 1px solid #cbd5e1;

    border-radius: 7px;

    font-size: 15px;

    margin-bottom: 12px;

    font-family: Arial, sans-serif;
}

textarea {

    min-height: 90px;

    resize: vertical;
}

button {

    background: #0b6e5f;

    color: white;

    border: none;

    border-radius: 7px;

    padding: 12px 22px;

    font-size: 15px;

    cursor: pointer;
}

button:hover {

    background: #084f45;
}

.result {

    background: #e8f5f1;

    padding: 18px;

    margin-top: 20px;

    border-radius: 8px;
}

.arabic {

    direction: rtl;

    text-align: right;

    font-size: 21px;

    line-height: 2;

    font-family: Tahoma, Arial, sans-serif;
}

.score {

    font-size: 28px;

    color: #0b6e5f;

    font-weight: bold;
}

img {

    max-width: 100%;

    height: auto;

    border-radius: 8px;

    margin-top: 10px;
}

.error {

    color: #c0392b;

    background: #fdecea;

    padding: 12px;

    border-radius: 7px;
}

footer {

    text-align: center;

    color: #64748b;

    font-size: 13px;

    margin-top: 30px;
}

</style>

</head>


<body>


<header>

<h1>Arabic AI Education Assistant</h1>

<p>
AI-Powered Image Captioning and Automated Answer Evaluation
</p>

</header>


<!-- MODULE 1 -->

<section>

<h2>Module 1: Image Captioning</h2>

<p>
Upload an image to generate an English caption
and its Arabic translation.
</p>


<form method="POST"
action="/caption"
enctype="multipart/form-data">

<label>Select an Image</label>

<input
type="file"
name="image"
accept="image/*"
required
>

<button type="submit">
Generate Caption
</button>

</form>


{% if cap %}

<div class="result">

<h3>Uploaded Image</h3>

<img
src="data:image/jpeg;base64,{{ cap.img }}"
alt="Uploaded Image"
>

<h3>English Caption</h3>

<p>{{ cap.en }}</p>

<h3>Arabic Caption</h3>

<p class="arabic">{{ cap.ar }}</p>

</div>

{% endif %}

</section>


<!-- MODULE 2 -->

<section>

<h2>Module 2: Student Answer Evaluation</h2>

<p>
Enter the question, teacher's reference answer
and student's answer to calculate the similarity score.
</p>


<form method="POST" action="/grade">

<label>Question (Arabic)</label>

<textarea
name="question"
placeholder="Enter the question in Arabic"
required
>{{ form.get('question', '') }}</textarea>


<label>Reference Answer (Arabic)</label>

<textarea
name="reference"
placeholder="Enter the teacher's reference answer"
required
>{{ form.get('reference', '') }}</textarea>


<label>Student Answer (Arabic)</label>

<textarea
name="student"
placeholder="Enter the student's answer"
required
>{{ form.get('student', '') }}</textarea>


<button type="submit">
Evaluate Answer
</button>

</form>


{% if result %}

<div class="result">

<h3>Evaluation Result</h3>

<p class="score">
Score: {{ result.score }} / 10
</p>

<h3>Feedback</h3>

<p class="arabic">{{ result.note }}</p>

</div>

{% endif %}


{% if error %}

<p class="error">{{ error }}</p>

{% endif %}

</section>


<footer>

<p>
Arabic AI Education Assistant | Machine Learning Project
</p>

</footer>


</body>

</html>
"""


# ============================================================
# 8. RENDER WEB PAGE
# ============================================================

def page(**kwargs):

    kwargs.setdefault("form", {})

    kwargs.setdefault("cap", None)

    kwargs.setdefault("result", None)

    kwargs.setdefault("error", None)

    return render_template_string(
        PAGE,
        **kwargs
    )


# ============================================================
# 9. HOME ROUTE
# ============================================================

@app.route("/", methods=["GET"])
def home():

    return page()


# ============================================================
# 10. IMAGE CAPTIONING ROUTE
# ============================================================

@app.route("/caption", methods=["POST"])
def caption():

    uploaded_file = request.files.get("image")

    if not uploaded_file or not uploaded_file.filename:

        return page(
            error="Please select an image."
        )

    try:

        # Read uploaded image
        img = Image.open(
            uploaded_file
        ).convert("RGB")

        # Generate English caption
        english_caption = beam_caption(img)

        # Translate caption into Arabic
        arabic_caption = to_arabic(
            english_caption
        )

        # Convert image into base64
        buffer = io.BytesIO()

        img.save(
            buffer,
            format="JPEG"
        )

        image_data = base64.b64encode(
            buffer.getvalue()
        ).decode("utf-8")

        return page(
            cap={
                "en": english_caption,
                "ar": arabic_caption,
                "img": image_data
            }
        )

    except Exception as e:

        print("Captioning error:", e)

        return page(
            error="Unable to generate caption. Please try another image."
        )


# ============================================================
# 11. ANSWER EVALUATION ROUTE
# ============================================================

@app.route("/grade", methods=["POST"])
def grade_route():

    question = request.form.get(
        "question", ""
    ).strip()

    reference = request.form.get(
        "reference", ""
    ).strip()

    student = request.form.get(
        "student", ""
    ).strip()

    form_data = {
        "question": question,
        "reference": reference,
        "student": student
    }

    if not question or not reference or not student:

        return page(
            form=form_data,
            error="Please fill in all three fields."
        )

    try:

        result = grade(
            reference,
            student
        )

        if result is None:

            return page(
                form=form_data,
                error="Please enter valid answers."
            )

        return page(
            form=form_data,
            result=result
        )

    except Exception as e:

        print("Evaluation error:", e)

        return page(
            form=form_data,
            error="Unable to evaluate the answer. Please try again."
        )


# ============================================================
# 12. RUN FLASK APPLICATION
# ============================================================

if __name__ == "__main__":

    print("\n======================================")
    print(" Arabic AI Education Assistant")
    print("======================================")
    print("Open your browser at:")
    print("http://127.0.0.1:5000")
    print("======================================\n")

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=False
    )
