# 🎬 CineMind — Aspect-Aware Movie Intelligence & Personalized Recommendation System
 
An NLP-powered movie intelligence prototype that understands not just *whether* a viewer likes a movie, but *what* they like or dislike about it — and uses those preferences to recommend movies tailored to their taste.
 
CineMind combines Transformer-based sentiment analysis, Aspect-Based Sentiment Analysis (ABSA), semantic embeddings, and preference-aware recommendation in an integrated Streamlit application.
 
> **Project status:** working research prototype. The sentiment classifier is benchmarked; recommendation quality has **not** yet been evaluated against baselines (see [Evaluation Status](#-evaluation-status)).
 
---
 
## 📌 Overview
 
Traditional movie recommendation systems often rely on ratings, popularity, or broad genre preferences. However, two users who enjoy the same genre may have completely different preferences when it comes to storytelling, acting, pacing, cinematography, or dialogue.
 
CineMind addresses this limitation by moving beyond overall sentiment classification toward **aspect-level preference understanding**. The system analyzes movie reviews, extracts opinion-bearing aspects, identifies their associated sentiment, builds structured user preference profiles, and uses those profiles to rank movies.
 
### Core Capabilities
 
- Transformer-based movie review sentiment classification (fine-tuned DistilBERT, 91.02% on the IMDb test set)
- Aspect-Based Sentiment Analysis (ABSA) with evidence filtering and rejection reasons
- Aspect-level user preference extraction and persistent, de-duplicated profiles
- Semantic movie representations (plot and metadata embeddings)
- Preference-aware recommendation with a negative-preference penalty and genre stance
- Explainable sentiment predictions using Integrated Gradients
- Interactive Streamlit application
 
---
 
## 🧱 What Is Built Here vs. What Is Reused
 
| Component | Reused (pretrained / public) | Built in this project |
| :--- | :--- | :--- |
| Overall sentiment | `distilbert-base-uncased`, IMDb dataset | Fine-tuning, benchmark against five baselines, error analysis, Integrated Gradients explanations |
| Aspect sentiment | Pretrained DeBERTa-v3 ABSA checkpoints (`yangheng/*`), spaCy | Aspect–opinion extraction rules, evidence spans, confidence threshold (0.80), rule-based filters for non-evaluative modifiers and hedged statements, rejection reasons |
| Movie representation | `sentence-transformers/all-MiniLM-L6-v2` | Separate plot and metadata embeddings for ~4,803 movies |
| Profiles and ranking | — | JSON preference profiles, SHA-256 duplicate-review detection, safe file writes, profile isolation, genre stance, negative-preference penalty, ranking logic |
| Application | Streamlit, Captum | Integration of all components into one interface |
 
---
 
## 🏗️ System Architecture
 
```text
Review Understanding → Preference Learning → Movie Representation → Personalized Ranking
```
 
1. **Sentiment Analysis:** Classifies movie reviews as positive or negative using a fine-tuned DistilBERT model.
2. **Aspect Extraction:** Identifies relevant movie aspects and opinion expressions from review text.
3. **Aspect Sentiment Analysis:** Determines the sentiment associated with individual aspects rather than assigning only one sentiment to the entire review.
4. **Evidence Filtering:** Applies a confidence threshold and rule-based filters; rejected pairs are kept with a reason.
5. **Preference Profiling:** Aggregates accepted aspect-level evidence into a user-specific profile.
6. **Semantic Representation:** Uses sentence embeddings to represent movie plots and metadata.
7. **Recommendation Ranking:** Combines semantic similarity, preference evidence, and genre stance to rank movies.
 
---
 
## 🤖 1. Transformer-Based Sentiment Analysis
 
CineMind incorporates a fine-tuned **DistilBERT** model for contextual movie-review sentiment classification. Unlike bag-of-words approaches, transformer models capture contextual relationships between words, allowing the classifier to interpret sentiment in complex review sentences.
 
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
 
| Model | Test Accuracy |
| :--- | ---: |
| **DistilBERT** | **91.02%** |
| Logistic Regression (TF-IDF) | 89.95% |
| Linear SVM (TF-IDF) | 89.11% |
| Multinomial Naive Bayes (TF-IDF) | 86.83% |
| Bidirectional LSTM (BiLSTM) | 77.07% |
| LSTM | 75.63% |
 
*This benchmark measures the sentiment-classification component only. It says nothing about recommendation quality.*
 
### DistilBERT Classification Results
 
| Class | Precision | Recall | F1-Score |
| :--- | ---: | ---: | ---: |
| Negative | 0.9141 | 0.9056 | 0.9098 |
| Positive | 0.9065 | 0.9149 | 0.9107 |
 
```text
Confusion Matrix:
[[11320  1180]
 [ 1064 11436]]
```
 
---
 
## 🎯 2. Aspect-Based Sentiment Analysis (ABSA)
 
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
- Evidence filtering: 0.80 confidence threshold plus rules for non-evaluative modifiers and hedged statements
- Evaluation scripts for comparing extraction strategies and investigating classification inconsistencies
 
### Known Limitations
 
- Extraction relies on dependency rules and heuristics, which can fail on implicit opinions, sarcasm, negation, and long-distance relations.
- DeBERTa confidence scores have not been calibrated.
- Filters improve precision on known error patterns but can reject valid opinions.
 
---
 
## 👤 3. Personalized User Preference Profiling
 
CineMind transforms accepted opinions into structured, user-specific preference profiles stored as JSON.
 
- Aggregation of positive and negative aspect-level evidence
- Evidence stored with aspect, opinion, sentiment, confidence, and a review identifier
- Duplicate submissions detected using a SHA-256 hash of the normalized review
- Safe writes (temporary file and replace) and profile isolation between users
- Genre preference and stance integration
 
Profiles store extracted evidence, not the full text of reviews.
 
---
 
## 🧠 4. Semantic Movie Representation
 
- **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2`
- **Vector Space:** 384-dimensional dense embeddings
- **Catalogue:** 4,803 movie entries; plot text and metadata text are embedded separately
 
---
 
## 🍿 5. Preference-Aware Personalized Movie Recommendation
 
The recommender compares the user's preference text with each movie's plot and metadata embeddings, then adjusts the ranking using preference evidence and genre stance.
 
- **Semantic similarity:** plot similarity (weight 0.65) and metadata similarity (weight 0.35)
- **Negative preferences:** disliked evidence reduces a movie's score (penalty parameter 0.65)
- **Genre stance:** a soft ranking adjustment, not a hard exclusion; shrinkage prevents sparse evidence from being treated as definitive
- **Output:** top 10 recommendations
 
These weights are hand-chosen implementation parameters. They have **not** been tuned or validated against relevance judgements.
 
### Key Modules
 
- `aspect_weighted_recommender.py`
- `personalized_recommender.py`
- `profile_updater.py`
- `genre_stance.py`
- `specific_preference_profile.py`
 
---
 
## 🔍 6. Explainable AI & Error Analysis
 
CineMind uses **Captum** Layer Integrated Gradients to inspect how individual input tokens contribute to DistilBERT's sentiment predictions.
 
- Token-level attribution scores
- Review-level prediction analysis
- False-positive and false-negative investigation
- Confusion-matrix-based error analysis
 
Attributions explain a model output; they are not proof that the prediction is correct.
 
---
 
## 🖥️ 7. Interactive Streamlit Application
 
The app has three workflows:
 
1. **Explain Prediction** — submit a review, see overall sentiment and token-level attribution.
2. **Review to Profile** — run ABSA, inspect accepted and rejected aspect–opinion pairs, update a profile.
3. **Recommendations** — load a profile and the catalogue, and view ranked movies.
 
<!--
Uncomment these once the screenshots are saved in docs/images/
 
![Explain Prediction](docs/images/streamlit-explain.png)
![Review to Profile](docs/images/streamlit-review-profile.png)
![Recommendations](docs/images/streamlit-recommendations.png)
-->
 
---
 
## ✅ Evaluation Status
 
| Area | Status |
| :--- | :--- |
| Overall sentiment (DistilBERT) | 91.02% accuracy on the 25,000-review IMDb test set |
| ABSA service | 16-review regression suite and adapter parity checks pass |
| Evidence filters | 9 targeted filter cases pass |
| Profile updater | Duplicate detection, profile isolation, protected-profile and safe-write tests pass |
| Streamlit app | Smoke test and live workflow demonstration completed |
| ABSA accuracy | **No manually annotated gold set yet** (no precision/recall/F1) |
| Recommendation quality | **Not yet benchmarked** — no relevance-labelled evaluation or baseline comparison |
 
The tests are software and regression checks. They show that the components work together; they do not show that the recommendations are better than a simpler baseline.
 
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
├── report/
├── utils/
├── requirements.txt
└── README.md
```
 
---
 
## ⚙️ Installation and Execution
 
### 1. Clone the repository
 
```bash
git clone https://github.com/harshtandel823-de/CineMind.git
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
 
Create a `.env` file in the project root containing your TMDB API key (the variable name is read in `utils/tmdb_client.py`). Never commit `.env` or any API key to GitHub.
 
### 5. Add the sentiment model weights
 
The tokenizer and config for the fine-tuned DistilBERT model are in `models/distilbert_sentiment_model/`, but the weights file (`model.safetensors`) is not stored in this repository because of its size. The **Explain Prediction** tab needs it. Place the file in that folder before launching the app.
 
<!-- TODO: upload the weights to the Hugging Face Hub and replace this note with a download link. -->
 
### 6. Launch the application
 
```bash
streamlit run app/app.py
```
 
> **Note:** Other datasets and generated artifacts (for example the movie embeddings) may also need to be generated locally, since large files are excluded from the repository. `src/recommendation/generate_embeddings.py` creates the embeddings.
 
---
 
## 📄 Project Report
 
A detailed write-up is in [`report/`](report/).
 
---
 
## 🚀 Future Improvements
 
- Evaluate recommendation quality using **Precision@K**, **Recall@K**, **NDCG@K**, and ranking-based metrics against genre-only, plot-only, and plot-plus-metadata baselines.
- Build a manually annotated movie-review ABSA set and report extraction and sentiment precision, recall, and F1.
- Calibrate ABSA confidence scores and choose thresholds on validation data.
- Incorporate explicit user feedback loops to continuously refine preference profiles.
- Develop hybrid recommendation strategies combining collaborative and content-based filtering.
- Surface human-readable recommendation explanations highlighting the exact aspect signals behind each suggested movie.
 
---
 
## 🌟 Vision
 
CineMind aims to understand the viewer behind the rating. By combining contextual sentiment analysis, aspect-level opinion extraction, semantic representations, and personalized recommendation, the project explores a more nuanced approach to capturing movie taste.
 
