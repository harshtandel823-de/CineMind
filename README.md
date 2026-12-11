# 🎬 CineMind — Aspect-Aware Movie Intelligence & Personalized Recommendation System

An NLP-powered movie intelligence platform that understands not just *whether* a viewer likes a movie, but *what* they like or dislike about it — and uses those preferences to recommend movies tailored to their taste.

CineMind combines Transformer-based sentiment analysis, Aspect-Based Sentiment Analysis (ABSA), semantic embeddings, and personalized recommendation techniques in an integrated Streamlit application.

---

## 📌 Overview

Traditional movie recommendation systems often rely on ratings, popularity, or broad genre preferences. However, two users who enjoy the same genre may have completely different preferences when it comes to storytelling, acting, pacing, cinematography, or dialogue.

CineMind addresses this limitation by moving beyond overall sentiment classification toward **aspect-level preference understanding**. The system analyzes movie reviews, extracts opinion-bearing aspects, identifies their associated sentiment, builds structured user preference profiles, and uses those profiles to generate personalized movie recommendations.

### Core Capabilities

- Transformer-based movie review sentiment classification
- Aspect-Based Sentiment Analysis (ABSA) for fine-grained opinion understanding
- Aspect-level user preference extraction and profiling
- Semantic movie representations using sentence embeddings
- Aspect-weighted personalized movie recommendation
- Genre preference and stance modeling
- Explainable sentiment predictions using Integrated Gradients
- Interactive Streamlit application

---

## 🏗️ System Architecture

The CineMind pipeline connects NLP-based review understanding with personalized recommendation:

```text
Review Understanding → Preference Learning → Movie Representation → Personalized Ranking
```

1. **Sentiment Analysis:** Classifies movie reviews as positive or negative using a fine-tuned DistilBERT model.
2. **Aspect Extraction:** Identifies relevant movie aspects and opinion expressions from review text.
3. **Aspect Sentiment Analysis:** Determines the sentiment associated with individual aspects rather than assigning only one sentiment to the entire review.
4. **Preference Profiling:** Aggregates aspect-level evidence into structured user preference profiles.
5. **Semantic Representation:** Uses sentence embeddings to represent movie descriptions and capture semantic similarity.
6. **Recommendation Ranking:** Combines aspect-level preferences, semantic relevance, and genre stance to rank candidate movies.

---

## 🤖 1. Transformer-Based Sentiment Analysis

CineMind incorporates a fine-tuned **DistilBERT** model for contextual movie-review sentiment classification. Unlike traditional bag-of-words approaches, transformer models capture contextual relationships between words, allowing the classifier to interpret sentiment in complex review sentences.

### Dataset: IMDb Large Movie Review Dataset

- **50,000** labeled movie reviews (balanced positive and negative classes)
- **25,000** training reviews (split into 20,000 training and 5,000 validation reviews)
- **25,000** independent test reviews held out for final evaluation

### Model Configuration

- **Architecture:** DistilBERT (`distilbert-base-uncased`)
- **Fine-tuning:** 3 epochs
- **Maximum Sequence Length:** 256 tokens
- **Training Environment:** Google Colab with GPU acceleration
- **Test Accuracy:** **91.02%**

### Model Benchmarking

DistilBERT outperformed all classical machine learning and recurrent neural network baselines evaluated during development:

| Model | Test Accuracy |
| :--- | ---: |
| **DistilBERT** | **91.02%** |
| Logistic Regression (TF-IDF) | 89.95% |
| Linear SVM (TF-IDF) | 89.11% |
| Multinomial Naive Bayes (TF-IDF) | 86.83% |
| Bidirectional LSTM (BiLSTM) | 77.07% |
| LSTM | 75.63% |

*The benchmark establishes the performance of the sentiment-classification component. CineMind's recommendation pipeline extends beyond this classification task.*

---

## 🎯 2. Aspect-Based Sentiment Analysis (ABSA)

*From understanding overall sentiment to understanding individual opinions.*

A single movie review often contains multiple opinions with conflicting sentiment polarities. For example:

> *"The cinematography was stunning, but the screenplay was painfully slow."*

A traditional sentiment classifier assigns only an overall negative or mixed label. An aspect-aware system instead extracts granular opinions:

| Aspect | Sentiment |
| :--- | :--- |
| Cinematography | Positive |
| Screenplay | Negative |
| Pacing | Negative |

### Technical Components

- DeBERTa-based aspect extraction using `yangheng/deberta-v3-base-end2end-absa`
- Aspect sentiment classification using `yangheng/deberta-v3-base-absa-v1.1`
- Aspect taxonomy and registry for structured aspect representation
- Opinion-to-aspect integration
- Context-sensitive extraction and sentiment diagnostics
- Evaluation scripts for comparing extraction strategies and investigating classification inconsistencies

### Why This Matters

ABSA enables CineMind to distinguish between viewers who enjoy different elements of the same movie. Two users may both give a movie a positive rating:

- **User A** prefers strong storytelling and character development.
- **User B** prefers cinematography, visual effects, and action sequences.

Their resulting recommendations reflect these distinct underlying preferences.

---

## 👤 3. Personalized User Preference Profiling

CineMind transforms extracted opinions into structured preference profiles. Rather than relying exclusively on overall movie ratings, the system uses aspect-level evidence to model what a user values.

The preference profiling pipeline includes:

- Aggregation of positive and negative aspect-level evidence
- Structured representation of user preferences
- Dynamic profile updates based on new review evidence
- Genre preference and stance integration
- Profile deduplication and evidence management

---

## 🧠 4. Semantic Movie Representation

CineMind uses sentence-transformer embeddings to capture rich semantic information about movies beyond keyword or genre matching.

- **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2`
- **Vector Space:** 384-dimensional dense embeddings
- **Catalogue Size:** ~4,803 movie entries with corresponding semantic features

---

## 🍿 5. Aspect-Weighted Personalized Movie Recommendation

*The central recommendation component of CineMind.*

The recommendation engine combines a user's preference profile with movie-level semantic and aspect information to rank candidates by how closely they align with individual taste.

### Recommendation Components

- **Aspect-Aware Matching:** Uses extracted aspect preferences to evaluate movie relevance.
- **Semantic Similarity:** Compares user interests and movie representations via cosine similarity.
- **Genre Stance:** Incorporates positive or negative genre preferences.
- **Preference-Weighted Ranking:** Assigns higher weight to aspects that matter most to the user.
- **Personalized Profiles:** Continuously incorporates accumulated preference evidence.

### Key Modules

- `aspect_weighted_recommender.py`
- `personalized_recommender.py`
- `profile_updater.py`
- `genre_stance.py`
- `specific_preference_profile.py`

---

## 🔍 6. Explainable AI & Error Analysis

CineMind explores model interpretability through **Captum** and **Integrated Gradients** to inspect how individual input tokens contribute to sentiment predictions.

### Explainability & Diagnostics

- Integrated Gradients-based token attribution
- Review-level prediction analysis
- False-positive and false-negative investigation
- Confusion-matrix-based error analysis

### DistilBERT Classification Results

| Class | Precision | Recall | F1-Score |
| :--- | ---: | ---: | ---: |
| Negative | 0.9141 | 0.9056 | 0.9098 |
| Positive | 0.9065 | 0.9149 | 0.9107 |

**Overall Test Accuracy:** **91.02%**

```text
Confusion Matrix:
[[11320  1180]
 [ 1064 11436]]
```

---

## 🖥️ 7. Interactive Streamlit Application

CineMind unifies its NLP and recommendation pipelines in an interactive Streamlit interface. Users can run real-time sentiment analysis, inspect aspect-level breakdowns, and receive personalized movie recommendations without interacting directly with underlying scripts.

---

## 🛠️ Technology Stack

| Category | Technologies |
| :--- | :--- |
| **Programming** | Python |
| **NLP & Transformers** | Hugging Face Transformers, DeBERTa, DistilBERT, spaCy |
| **Machine Learning** | Scikit-learn |
| **Deep Learning** | PyTorch |
| **Aspect-Based Sentiment Analysis** | DeBERTa-based ABSA models (`yangheng/deberta-v3-base-*`) |
| **Explainable AI** | Captum, Integrated Gradients |
| **Semantic Embeddings** | Sentence Transformers (`all-MiniLM-L6-v2`) |
| **Similarity** | Cosine Similarity |
| **Application** | Streamlit |
| **Data Processing** | Pandas, NumPy |
| **Development** | Google Colab, VS Code, Git, GitHub |

---

## 📂 Project Structure

```text
CineMind/
│
├── app/
│   └── app.py
│
├── src/
│   ├── analysis/
│   └── recommendation/
│       ├── absa_service.py
│       ├── absa_preference_integration.py
│       ├── aspect_registry.py
│       ├── aspect_taxonomy.py
│       ├── aspect_weighted_recommender.py
│       ├── personalized_recommender.py
│       ├── profile_updater.py
│       ├── genre_stance.py
│       ├── generate_embeddings.py
│       └── ...
│
├── scripts/
├── tests/
├── models/
├── notebooks/
├── results/
├── utils/
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation and Execution

### 1. Clone the repository

```bash
git clone [https://github.com/harshtandel823-de/CineMind.git](https://github.com/harshtandel823-de/CineMind.git)
cd CineMind
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
```

On Windows (PowerShell):

```powershell
venv\Scripts\Activate.ps1
```

On macOS/Linux:

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root for required API credentials. Do not commit API tokens or secrets to GitHub.

### 5. Launch the application

```bash
streamlit run app/app.py
```

> **Note:** Model checkpoints, datasets, and generated artifacts may need to be downloaded or generated separately, as large files are excluded from the Git repository.

---

## ✨ Project Highlights

- Built a transformer-based sentiment classification pipeline achieving **91.02%** test accuracy on the IMDb benchmark.
- Integrated DeBERTa-based Aspect-Based Sentiment Analysis to extract fine-grained movie-review opinions.
- Designed structured aspect-level user preference profiling with genre stance modeling.
- Generated 384-dimensional semantic movie representations using MiniLM embeddings across ~4,803 titles.
- Implemented an aspect-weighted personalized movie recommendation engine.
- Added Explainable AI diagnostics using Captum Integrated Gradients.
- Packaged the end-to-end NLP and recommendation workflow into an interactive Streamlit app.

---

## 🚀 Future Improvements

- Evaluate recommendation quality using **Precision@K**, **Recall@K**, **NDCG@K**, and ranking-based metrics.
- Improve aspect extraction using manually annotated movie-domain evaluation datasets.
- Incorporate explicit user feedback loops to continuously refine preference profiles.
- Develop hybrid recommendation strategies combining collaborative and content-based filtering.
- Surface human-readable recommendation explanations highlighting the exact aspect signals behind each suggested movie.

---

## 🌟 Vision

CineMind aims to understand the viewer behind the rating. By combining contextual sentiment analysis, aspect-level opinion extraction, semantic representations, and personalized recommendation, the project explores a more nuanced approach to capturing movie taste.
