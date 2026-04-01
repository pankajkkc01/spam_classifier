# SMS/Email Spam Classifier

A machine learning project that classifies SMS and Email messages as **Spam** or **Ham (Not Spam)** using Natural Language Processing (NLP) and a Multinomial Naive Bayes classifier. The project includes a full training pipeline in a Jupyter Notebook and a live web application built with Streamlit.

---

## Project Structure

```
spam_classifier/
├── app.py              # Streamlit web application
├── notebook.ipynb      # Full training pipeline (Jupyter Notebook)
├── spam.csv            # Dataset (5,572 labeled messages)
├── model.pkl           # Trained Multinomial Naive Bayes model
├── vectorizer.pkl      # Fitted TF-IDF vectorizer
├── requirements.txt    # Python dependencies
└── myenv/              # Virtual environment
```

---

## How to Run

### Step 1 — Clone or Download the Project

Make sure all files are in the same folder (`spam_classifier/`).

### Step 2 — Create and Activate Virtual Environment

```bash
python -m venv myenv
```

**On Windows:**
```bash
myenv\Scripts\activate
```

**On Mac/Linux:**
```bash
source myenv/bin/activate
```

### Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Download NLTK Data (first time only)

Open a Python shell and run:

```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
```

### Step 5 — Run the Web App

```bash
streamlit run app.py
```

Then open your browser and go to: **http://localhost:8501**

---

## Dataset

- **File:** `spam.csv`
- **Source:** SMS Spam Collection Dataset
- **Total Messages:** 5,572
- **Columns used:**
  - `v1` → Label (`ham` or `spam`)
  - `v2` → Message text
- **Class Distribution:**
  - Ham (Not Spam): ~86.6% (~4,825 messages)
  - Spam: ~13.4% (~747 messages)

> The dataset is imbalanced — ham messages are much more than spam. This is why **Precision** is used as the primary evaluation metric instead of Accuracy.

---

## Step-by-Step: What Was Done in the Notebook

### Step 1 — Import Libraries

Libraries used:
- `pandas`, `numpy` — data handling
- `matplotlib`, `seaborn` — visualization
- `sklearn` — ML models and vectorization
- `nltk` — text preprocessing

---

### Step 2 — Load & Clean the Data

```python
df = pd.read_csv("spam.csv", encoding="latin-1")
```

- Dropped unnecessary columns: `Unnamed: 2`, `Unnamed: 3`, `Unnamed: 4`
- Renamed columns: `v1` → `target`, `v2` → `text`
- Encoded labels using `LabelEncoder`: `ham` → `0`, `spam` → `1`
- Removed duplicate rows

---

### Step 3 — Exploratory Data Analysis (EDA)

Engineered 3 new features to understand message patterns:

| Feature | Description |
|---|---|
| `num_char` | Number of characters in the message |
| `num_words` | Number of words (via NLTK tokenizer) |
| `num_sent` | Number of sentences |

- Plotted a pie chart to visualize ham vs. spam distribution
- Observed that spam messages are generally longer and contain more words

---

### Step 4 — Text Preprocessing

A custom function `transform_text()` was built to clean each message:

```
Raw Text
   ↓ Convert to lowercase
   ↓ Tokenize into individual words
   ↓ Remove non-alphanumeric characters (special chars, punctuation)
   ↓ Remove English stopwords (e.g., "the", "is", "in")
   ↓ Apply Porter Stemming (e.g., "running" → "run")
   ↓ Return cleaned string
```

This preprocessing is applied to every message — both during training and during prediction in the app.

---

### Step 5 — Feature Vectorization (TF-IDF)

```python
from sklearn.feature_extraction.text import TfidfVectorizer
tfidf = TfidfVectorizer(max_features=3000)
```

- Converts text into numerical vectors
- `max_features=3000` — keeps only the top 3,000 most important words
- TF-IDF weighs words by how unique and important they are per message
- Also tested `CountVectorizer` (Bag of Words) — TF-IDF performed better

---

### Step 6 — Train/Test Split

```python
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=2)
```

- 80% data used for training, 20% for testing
- `random_state=2` ensures reproducibility

---

### Step 7 — Model Training & Comparison

Three Naive Bayes variants were tested:

| Model | Accuracy | Precision |
|---|---|---|
| GaussianNB | Lower | Lower |
| BernoulliNB | Good | Good |
| **MultinomialNB** | **~97.9–98.4%** | **1.0 (Perfect)** |

**MultinomialNB was selected** because it achieved **100% Precision** — meaning it never incorrectly labeled a legitimate message as spam.

---

### Step 8 — Evaluation

**Confusion Matrix:**

```
              Predicted Ham   Predicted Spam
Actual Ham        896              0
Actual Spam        42             96
```

- **True Negatives (ham correctly identified):** 896
- **False Positives (ham labeled as spam):** 0
- **False Negatives (spam missed):** 42
- **True Positives (spam correctly caught):** 96

**Why Precision over Accuracy?**
- The dataset is imbalanced (more ham than spam)
- A model that always predicts "ham" would still get ~86% accuracy
- Precision measures: *of all messages flagged as spam, how many actually are?*
- 100% Precision = zero legitimate messages sent to spam folder

---

### Step 9 — Save the Model

```python
import pickle
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(tfidf, open("vectorizer.pkl", "wb"))
```

Both the trained model and vectorizer are saved so the web app can load and use them without retraining.

---

## How the Web App Works (`app.py`)

Built using **Streamlit** — a Python framework for building data apps.

**Prediction flow:**

```
User types message
       ↓
transform_text() — same preprocessing as training
       ↓
tfidf.transform() — convert to numerical vector
       ↓
model.predict() — MultinomialNB classifies it
       ↓
Display result: "spam" or "not spam"
```

**UI Components:**
- Text input box for the message
- "Predict" button
- Result displayed as a header

---

## Dependencies

```
numpy==2.4.2
pandas==3.0.1
scikit-learn==1.4.2
nltk==3.9.3
joblib==1.3.2
streamlit==1.25.0
```

Install all at once:
```bash
pip install -r requirements.txt
```

---

## Key Takeaways

- Traditional ML (Naive Bayes + TF-IDF) works very well for text classification
- Text preprocessing (stemming, stopword removal) is critical for good results
- Precision is the right metric for imbalanced spam detection problems
- Streamlit makes it easy to deploy ML models as interactive web apps
