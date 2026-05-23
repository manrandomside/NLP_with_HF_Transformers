# Natural Language Processing with Hugging Face Transformers

Generative AI Guided Project on Cognitive Class by IBM

[![Python](https://img.shields.io/badge/Python-3.x-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=flat-square&logo=jupyter&logoColor=white)](https://jupyter.org/)
[![Hugging Face](https://img.shields.io/badge/🤗%20Hugging%20Face-Transformers-FFD21E?style=flat-square)](https://huggingface.co/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)

---

## Name : Firman Fadilah

---

## My todo :

### 1. Example 1 - Sentiment Analysis

```python
# TODO :
classifier = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
classifier("This food price prediction platform has been incredibly helpful for my small restaurant business, the weekly forecasts are accurate and saved us a lot of money on ingredient purchases.")
```

Result:

```
[{'label': 'POSITIVE', 'score': 0.9967005848884583}]
```

Analysis on example 1: Model `distilbert-base-uncased-finetuned-sst-2-english` berhasil mengenali kalimat ulasan positif tentang platform Pangan Pintar dengan confidence sangat tinggi (99.67%). Ini menunjukkan model sentiment analysis yang dilatih dengan SST-2 dataset cukup robust dalam menangkap sinyal sentimen positif dari kata-kata seperti "incredibly helpful", "accurate", dan "saved us a lot of money", bahkan ketika kalimatnya panjang dan kontekstual seperti review nyata. Kasus ini sangat relevan untuk capstone Pangan Pintar karena bisa dipakai untuk menganalisis review pengguna platform di kemudian hari.

---

### 2. Example 2 - Topic Classification

```python
# TODO :
classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
classifier(
    "The price of chili peppers in Indonesia has surged dramatically during the rainy season due to reduced harvest yields and increased demand from households preparing for major holidays.",
    candidate_labels=["agriculture", "technology", "sports", "entertainment"],
)
```

Result:

```
{'sequence': 'The price of chili peppers in Indonesia has surged dramatically during the rainy season due to reduced harvest yields and increased demand from households preparing for major holidays.',
 'labels': ['agriculture', 'entertainment', 'technology', 'sports'],
 'scores': [0.44596046209335327,
  0.2647496163845062,
  0.17653793096542358,
  0.11275199800729752]}
```

Analysis on example 2: Model `bart-large-mnli` dengan pendekatan zero-shot classification berhasil mengklasifikasikan kalimat tentang lonjakan harga cabai ke kategori "agriculture" dengan skor tertinggi (44.6%), yang merupakan kategori paling tepat. Menariknya, label "entertainment" mendapat skor kedua (26.5%) yang mungkin tertarik karena ada kata "holidays" di kalimatnya. Zero-shot classification ini powerful karena tidak perlu fine-tuning ulang untuk kategori baru, cukup kasih daftar label kandidat dan model akan menentukan probabilitasnya. Pendekatan ini sangat berguna untuk Pangan Pintar kalau nanti ingin mengkategorikan berita atau konten yang berkaitan dengan komoditas pangan.

---

### 3. Example 3 and 3.5 - Text Generator

```python
# TODO :
generator = pipeline("text-generation", model="distilgpt2") # or change to gpt-2
generator(
    "Indonesian farmers have started adopting modern technology to monitor crop prices and",
    max_length=40,
    num_return_sequences=2,
)
```

Result:

```
[{'generated_text': 'Indonesian farmers have started adopting modern technology to monitor crop prices and determine which crops are being grown.'},
 {'generated_text': 'Indonesian farmers have started adopting modern technology to monitor crop prices and prices, an industry official said.'}]
```

Analysis on example 3: Model `distilgpt2` berhasil melanjutkan kalimat dengan dua variasi yang masuk akal secara grammatikal. Sequence pertama menambahkan konteks "determine which crops are being grown" yang relevan dengan pertanian, sedangkan sequence kedua memberikan nuansa berita dengan frase "an industry official said". Walaupun output dari distilgpt2 terkadang repetitive dan kurang kontekstual untuk domain spesifik (karena model ini versi distilled yang lebih ringan), hasilnya cukup koheren untuk demonstrasi text generation. Untuk hasil yang lebih bagus, kita bisa pakai model yang lebih besar seperti GPT-2 full atau model yang sudah di-fine-tune di domain pertanian.

```python
unmasker = pipeline("fill-mask", "distilroberta-base")
unmasker("Farmers use AI to <mask> food commodity prices in advance.", top_k=4)
```

Result:

```
[{'score': 0.7774404287338257,
  'token_str': ' predict',
  'sequence': 'Farmers use AI to predict food commodity prices in advance.'},
 {'score': 0.06626436859369278,
  'token_str': ' forecast',
  'sequence': 'Farmers use AI to forecast food commodity prices in advance.'},
 {'score': 0.021021761000156403,
  'token_str': ' track',
  'sequence': 'Farmers use AI to track food commodity prices in advance.'},
 {'score': 0.02008797414600849,
  'token_str': ' calculate',
  'sequence': 'Farmers use AI to calculate food commodity prices in advance.'}]
```

Analysis on example 3.5: Model `distilroberta-base` dengan task fill-mask berhasil menebak kata "predict" dengan confidence sangat tinggi (77.7%) sebagai pengisi `<mask>` yang paling masuk akal. Pilihan kedua "forecast" (6.6%) juga sangat relevan, diikuti "track" dan "calculate". Hasil ini menunjukkan model memahami konteks kalimat dengan baik, di mana AI dan harga komoditas memang biasanya dipasangkan dengan kata "predict" atau "forecast". Task fill-mask ini menarik karena menunjukkan kemampuan model dalam memahami konteks bahasa secara bidirectional (lihat kata sebelum dan sesudah mask), berbeda dengan text generation yang hanya melihat konteks sebelumnya.

---

### 4. Example 4 - Name Entity Recognition (NER)

```python
ner = pipeline("ner", model="dbmdz/bert-large-cased-finetuned-conll03-english", aggregation_strategy="simple")
ner("My name is Firman Fadilah and I am working on Pangan Pintar project at Infinite Learning in Batam Indonesia.")
```

Result:

```
[{'entity_group': 'PER',
  'score': 0.9993822,
  'word': 'Firman Fadilah',
  'start': 11,
  'end': 25},
 {'entity_group': 'ORG',
  'score': 0.9000293,
  'word': 'Pangan Pintar',
  'start': 46,
  'end': 59},
 {'entity_group': 'ORG',
  'score': 0.96171653,
  'word': 'Infinite Learning',
  'start': 71,
  'end': 88},
 {'entity_group': 'LOC',
  'score': 0.9915171,
  'word': 'Batam Indonesia',
  'start': 92,
  'end': 107}]
```

Analysis on example 4: Model `dbmdz/bert-large-cased-finetuned-conll03-english` berhasil mengidentifikasi 4 entitas dengan akurat: "Firman Fadilah" sebagai PERSON (99.9%), "Pangan Pintar" dan "Infinite Learning" sebagai ORGANIZATION (masing-masing 90% dan 96.2%), serta "Batam Indonesia" sebagai LOCATION (99.2%). Model bahkan bisa mengenali "Pangan Pintar" yang bukan nama organisasi populer di dataset training-nya sebagai ORG dengan confidence cukup tinggi, ini menunjukkan kemampuan generalisasi yang baik. Parameter `aggregation_strategy="simple"` digunakan menggantikan `grouped_entities=True` yang sudah deprecated, fungsinya untuk menggabungkan token-token yang termasuk entitas sama (misalnya "Firman" dan "Fadilah" jadi "Firman Fadilah"). NER ini bisa berguna untuk Pangan Pintar kalau mau ekstrak entitas seperti nama daerah, komoditas, atau institusi dari teks berita harga pangan.

---

### 5. Example 5 - Question Answering

```python
qa_model = pipeline("question-answering", model="distilbert-base-cased-distilled-squad")
question = "What does Pangan Pintar predict?"
context = "Pangan Pintar is an AI-based platform that predicts weekly food commodity prices across 34 provinces in Indonesia, helping small businesses and households anticipate price changes."
qa_model(question = question, context = context)
```

Result:

```
{'score': 0.8168400526046753,
 'start': 52,
 'end': 80,
 'answer': 'weekly food commodity prices'}
```

Analysis on example 5: Model `distilbert-base-cased-distilled-squad` (distilled version dari BERT yang di-fine-tune pada SQuAD dataset) berhasil mengekstrak jawaban "weekly food commodity prices" dari konteks yang diberikan dengan confidence 81.7%. Yang menarik dari QA extractive seperti ini, model tidak menghasilkan jawaban baru, melainkan menentukan span (rentang karakter) di dalam konteks yang merupakan jawaban paling tepat. Ini cocok untuk kasus di mana kita ingin jawaban yang faktual dan terverifikasi dari sumber teks, bukan jawaban hallucinated. Untuk Pangan Pintar, sistem QA seperti ini bisa dipakai sebagai chatbot bantuan di platform, di mana pengguna bertanya dan sistem mengambil jawaban dari dokumentasi atau FAQ.

---

### 6. Example 6 - Text Summarization

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

model_name = "sshleifer/distilbart-cnn-12-6"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

text = """
Indonesia faces significant challenges in managing the prices of strategic food commodities such as rice, chili, garlic, and cooking oil. These commodities are essential to daily life for millions of households, yet their prices often fluctuate dramatically due to seasonal factors, distribution challenges, and weather conditions. To address these challenges, an AI-based platform called Pangan Pintar was developed by a team of students to predict food prices one to two weeks ahead. The platform uses machine learning algorithms trained on four years of historical price data from 34 provinces. After comparing XGBoost and LSTM algorithms, XGBoost achieved superior accuracy with only 0.35 percent error compared to 4.74 percent for LSTM. This predictive capability helps small businesses, restaurants, and households plan their purchases more efficiently and respond to price changes proactively across the country.
"""

inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=1024)
summary_ids = model.generate(inputs["input_ids"], max_length=130, min_length=30, do_sample=False)
summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)
print(summary)
```

Result:

```
Pangan Pintar was developed by a team of students to predict food prices one to two weeks ahead. The platform uses machine learning algorithms trained on four years of historical price data from 34 provinces. XGBoost achieved superior accuracy with 0.35 percent error compared to 4.74 percent for LSTM.
```

Analysis on example 6: Model `sshleifer/distilbart-cnn-12-6` (distilled BART yang di-fine-tune pada CNN/DailyMail dataset) berhasil meringkas paragraf 140 kata menjadi 3 kalimat inti yang menangkap poin-poin paling penting: apa itu Pangan Pintar, bagaimana cara kerjanya, dan hasil eksperimen XGBoost vs LSTM. Model ini menggunakan pendekatan abstractive summarization, di mana model tidak hanya memotong kalimat dari teks asli, tapi juga merangkai ulang dengan kata-kata sendiri (meski dalam kasus ini hasilnya cukup mirip dengan input karena summary BART biasanya extract-heavy). Penggunaan `AutoModelForSeq2SeqLM` langsung tanpa `pipeline("summarization")` dilakukan karena task `summarization` sudah deprecated di Transformers versi baru, dan pendekatan ini lebih reliable untuk jangka panjang.

---

### 7. Example 7 - Translation

```python
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

model_name = "Helsinki-NLP/opus-mt-id-fr"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

text = "Harga cabai di Indonesia naik sangat tinggi saat musim hujan."
inputs = tokenizer(text, return_tensors="pt")
output_ids = model.generate(inputs["input_ids"])
print(tokenizer.decode(output_ids[0], skip_special_tokens=True))
```

Result:

```
Le prix des piments en Indonésie est très élevé pendant la saison des pluies.
```

Analysis on example 7: Model `Helsinki-NLP/opus-mt-id-fr` (model translation Indonesia ke Prancis dari proyek OPUS) berhasil menerjemahkan kalimat tentang harga cabai dengan akurat secara grammatikal dan natural. Hasil terjemahan "Le prix des piments en Indonésie est très élevé pendant la saison des pluies" menangkap dengan tepat semua entitas penting: "piments" (cabai), "Indonésie" (Indonesia), "très élevé" (sangat tinggi), dan "saison des pluies" (musim hujan). Model OPUS-MT ini dikenal sebagai salah satu open-source translation model paling solid untuk pasangan bahasa yang tidak terlalu mainstream seperti Indonesia ke Prancis. Untuk Pangan Pintar, kemampuan translation seperti ini bisa berguna kalau platform ingin di-internationalize untuk audiens global yang tertarik dengan riset harga pangan di Indonesia.

---

## Analysis on this project

Project guided ini memberikan exposure yang sangat komprehensif terhadap ekosistem Hugging Face Transformers, mulai dari sentiment analysis, topic classification, text generation, masked language modeling, named entity recognition, question answering, summarization, hingga translation. Yang paling saya pelajari adalah betapa powerful-nya pendekatan pre-trained model dengan transfer learning, di mana satu library `transformers` bisa mengakses ratusan model state-of-the-art untuk berbagai NLP task tanpa perlu training dari nol. Pipeline abstraction dari Hugging Face sangat memudahkan eksperimen cepat, walaupun saya juga belajar bahwa untuk task tertentu (terutama summarization dan translation) di versi Transformers terbaru, pendekatan manual dengan `AutoTokenizer + AutoModelForSeq2SeqLM` lebih reliable dibanding `pipeline()` karena beberapa task sudah deprecated. Selain itu, saya juga mengalami beberapa breaking changes seperti `grouped_entities=True` yang sudah diganti dengan `aggregation_strategy="simple"`, dan beberapa model legacy yang punya bug kompatibilitas tokenizer (seperti `Jean-Baptiste/camembert-ner`), yang mengajarkan pentingnya mengecek dokumentasi versi terbaru dan punya backup plan saat satu model error. Eksperimen dengan tema Pangan Pintar (capstone project saya) di setiap TODO membuat pembelajaran ini lebih kontekstual, karena saya bisa langsung membayangkan use case real-world untuk masing-masing task NLP di platform prediksi harga pangan yang sedang dibangun tim saya.
