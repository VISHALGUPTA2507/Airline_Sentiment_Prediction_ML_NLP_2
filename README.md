 <div align="center">

# ✈️ Airline Sentiment Prediction using NLP

**An end-to-end Natural Language Processing and Machine Learning project that analyzes airline customer feedback and classifies tweets into Positive, Negative, and Neutral sentiments using a Stacking Classifier.**

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-Data_Analysis-150458?logo=pandas)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine_Learning-F7931E?logo=scikit-learn&logoColor=white)
![NLP](https://img.shields.io/badge/NLP-Text_Classification-purple)
![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-FF4B4B?logo=streamlit)
![Accuracy](https://img.shields.io/badge/Test_Accuracy-80.02%25-brightgreen)
![License](https://img.shields.io/badge/License-MIT-green)

[Overview](#-overview) · [Dataset](#-dataset) · [Pipeline](#-pipeline-architecture) · [Results](#-model-performance) · [Quick Start](#-quick-start) · [Web App](#-streamlit-web-application)

</div>

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Project Objectives](#-project-objectives)
- [Dataset](#-dataset)
- [Exploratory Data Analysis](#-exploratory-data-analysis)
- [Data Preprocessing](#-data-preprocessing)
- [Pipeline Architecture](#-pipeline-architecture)
- [Model Training and Comparison](#-model-training--comparison)
- [Model Performance](#-model-performance)
- [Hyperparameter Tuning](#-hyperparameter-tuning)
- [Stacking Classifier](#-stacking-classifier)
- [Saved Model](#-saved-model-artifacts)
- [Streamlit Web Application](#-streamlit-web-application)
- [Quick Start](#-quick-start)
- [Repository Structure](#-repository-structure)
- [Key Learnings](#-key-learnings)
- [Limitations](#-limitations)
- [Future Improvements](#-future-improvements)
- [Troubleshooting](#-troubleshooting)
- [License](#-license)
- [Acknowledgements](#-acknowledgements)
- [Author](#-author)

---

## 📌 Overview

Airline companies receive thousands of customer reviews and tweets across social media platforms. Understanding customer opinions manually is time-consuming and difficult to scale.

This project uses Natural Language Processing (NLP) and Machine Learning techniques to automatically identify the sentiment expressed in airline-related tweets.

The system classifies customer feedback into three categories:

- 😊 **Positive** – Satisfied customers and positive experiences.
- 😐 **Neutral** – Informational or unbiased customer feedback.
- 😠 **Negative** – Complaints, dissatisfaction, and negative experiences.

The project implements an end-to-end NLP workflow, including data exploration, text preprocessing, feature extraction, model comparison, cross-validation, hyperparameter tuning, ensemble learning, and model deployment using Streamlit.

### Key Features

- Exploratory Data Analysis (EDA)
- Text cleaning and NLP preprocessing
- Tokenization, stopword removal, and lemmatization
- Bag-of-Words and TF-IDF feature extraction
- Comparison of four Machine Learning algorithms
- Stratified train-test splitting
- Pipeline implementation
- 5-fold cross-validation
- GridSearchCV hyperparameter optimization
- Stacking Classifier ensemble learning
- Model serialization using Joblib
- Streamlit-based sentiment prediction interface

---

## 🎯 Project Objectives

1. Analyze airline customer feedback using NLP.
2. Identify the sentiment distribution of customer tweets.
3. Transform unstructured text into numerical features.
4. Train and compare multiple classification algorithms.
5. Improve predictive performance through ensemble learning.
6. Evaluate models using accuracy, precision, recall, and F1-score.
7. Develop a reusable prediction model.
8. Deploy the trained model through a Streamlit web application.

---

## 🗂️ Dataset

The project uses the `Tweets.csv` dataset containing airline-related customer tweets.

| Property | Details |
|---|---|
| Dataset file | `Tweets.csv` |
| Total records | 14,640 |
| Input feature | `text` |
| Target variable | `airline_sentiment` |
| Target classes | 3 |
| Missing values | 0 in selected columns |
| Training samples | 11,712 |
| Testing samples | 2,928 |
| Train-test ratio | 80:20 |
| Random state | 42 |
| Splitting strategy | Stratified sampling |

### Target Classes

| Sentiment | Records | Distribution |
|---|---:|---:|
| Negative | 9,178 | 62.69% |
| Neutral | 3,099 | 21.17% |
| Positive | 2,363 | 16.14% |
| **Total** | **14,640** | **100%** |

The dataset is imbalanced, with negative sentiment representing the majority class. Therefore, macro F1-score is also considered during model evaluation.

---

## 📊 Exploratory Data Analysis

EDA was performed to understand the structure, quality, and distribution of the dataset.

### Analysis Performed

- Dataset dimensions and column inspection
- Data types and statistical summaries
- Missing-value analysis
- Duplicate record checking
- Target variable distribution
- Random customer tweet inspection
- Sentiment distribution visualization

### Sentiment Distribution

The target variable contains three sentiment categories:

- Negative
- Neutral
- Positive

A count plot was generated using Matplotlib and Seaborn to visualize the distribution.

---

## ⚙️ Data Preprocessing

Raw customer tweets contain URLs, mentions, hashtags, numbers, punctuation, and unnecessary words.

The following preprocessing operations were implemented:

1. **Lowercasing:** Convert all text into lowercase.
2. **URL Removal:** Remove website links and URLs.
3. **Mention Removal:** Remove the `@` symbol from mentions.
4. **Hashtag Processing:** Remove the hashtag symbol while retaining the associated word.
5. **Number Removal:** Remove numerical characters.
6. **Punctuation Removal:** Remove punctuation using Python string operations.
7. **Tokenization:** Split text into individual words using NLTK.
8. **Stopword Removal:** Remove English stopwords.
9. **Lemmatization:** Convert words into their base form using WordNetLemmatizer.
10. **Empty Text Checking:** Identify and remove empty cleaned-text records.

### Example

| Original Tweet | Processed Text |
|---|---|
| @VirginAmerica What @dhepburn said. | virginamerica dhepburn said |
| @VirginAmerica plus you've added commercials... | virginamerica plus youve added commercial experience |

The final processed text is stored in the `clean_text` column.

---

## 🧱 Pipeline Architecture

The final Stacking Classifier uses TF-IDF vectorization inside a Scikit-learn Pipeline.

```mermaid
flowchart TD
    A["Airline Tweets Dataset"] --> B["Data Cleaning and EDA"]
    B --> C["Text Preprocessing"]
    C --> D["Cleaned Text"]
    D --> E["Stratified Train-Test Split"]
    E --> F["TF-IDF Vectorization"]
    F --> G1["Logistic Regression"]
    F --> G2["Multinomial Naive Bayes"]
    F --> G3["Calibrated Linear SVM"]
    G1 --> H["Logistic Regression Meta-Learner"]
    G2 --> H
    G3 --> H
    H --> I["Final Sentiment Prediction"]
    I --> J["Streamlit Web Application"]
```

The final Pipeline contains:

- TF-IDF Vectorizer
- Base classification models
- Logistic Regression meta-classifier

The vectorizer is fitted on training text and reused for test and new predictions.

---

## 🤖 Model Training & Comparison

Four Machine Learning algorithms were trained and evaluated using TF-IDF features.

### Models Implemented

| Model | Description |
|---|---|
| Logistic Regression | Linear classification algorithm |
| Multinomial Naive Bayes | Probabilistic text classification |
| Linear SVM | Maximum-margin classification |
| Random Forest | Ensemble of decision trees |

All models were trained using the same training and testing split.

### Model Comparison

| Model | Test Accuracy |
|---|---:|
| Logistic Regression | 79.13% |
| Linear SVM | 77.97% |
| Random Forest | 75.41% |
| Multinomial Naive Bayes | 74.69% |

**Best individual model:** Logistic Regression with 79.13% test accuracy.

---

## 📈 Model Performance

### Final Model: Stacking Classifier

The Stacking Classifier combines multiple base learners and uses another classification model to make the final prediction.

**Base Models:**

- Logistic Regression
- Multinomial Naive Bayes
- Calibrated Linear Support Vector Machine

**Meta-Learner:**

- Logistic Regression

### Final Classification Report

| Sentiment | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Negative | 0.84 | 0.92 | 0.88 | 1,835 |
| Neutral | 0.65 | 0.55 | 0.60 | 620 |
| Positive | 0.78 | 0.63 | 0.70 | 473 |
| **Macro Average** | **0.76** | **0.70** | **0.72** | **2,928** |
| **Weighted Average** | **0.79** | **0.80** | **0.79** | **2,928** |

### Final Evaluation Metrics

| Metric | Score |
|---|---:|
| Test Accuracy | **80.02%** |
| Macro Precision | 0.76 |
| Macro Recall | 0.70 |
| Macro F1-Score | 0.72 |
| Weighted F1-Score | 0.79 |

The Stacking Classifier achieved the best test accuracy among the evaluated models.

---

## 🔍 Hyperparameter Tuning

GridSearchCV was implemented to optimize Logistic Regression.

### Parameters Explored

| Parameter | Values |
|---|---|
| TF-IDF max_features | 3000, 5000, 7000 |
| ngram_range | (1,1), (1,2) |
| C | 0.1, 1, 3, 5, 10 |
| Solver | liblinear, lbfgs |
| Cross-validation | 5-fold |
| Scoring | Macro F1-score |

### Best Parameters

```python
{
    'model__C': 5,
    'model__solver': 'liblinear',
    'tfidf__max_features': 7000,
    'tfidf__ngram_range': (1, 1)
}
```

**Best Cross-Validation Macro F1-Score:** 0.7114

---

## 🏆 Stacking Classifier

The final model uses the following architecture:

| Component | Algorithm |
|---|---|
| Base Model 1 | Logistic Regression |
| Base Model 2 | Multinomial Naive Bayes |
| Base Model 3 | Calibrated Linear SVM |
| Meta Model | Logistic Regression |
| Feature Extraction | TF-IDF |
| Internal CV | 5-fold |

The Stacking Classifier combines predictions from different algorithms to improve classification performance.

**Final Test Accuracy: 80.02%**

---

## 💾 Saved Model Artifacts

The complete trained Stacking Pipeline is saved using Joblib.

| File | Purpose |
|---|---|
| `airline_sentiment_stacking.pkl` | Complete trained TF-IDF and Stacking Classifier Pipeline |

### Save Model

```python
import joblib

joblib.dump(
    stacking,
    'airline_sentiment_stacking.pkl'
)
```

### Load Model

```python
import joblib

model = joblib.load(
    'airline_sentiment_stacking.pkl'
)
```

### Make Predictions

```python
sample_text = [
    "The flight was amazing and the staff were helpful",
    "My flight was delayed and the service was terrible",
    "The airline service was okay"
]

predictions = model.predict(sample_text)

for text, prediction in zip(sample_text, predictions):
    print("Review:", text)
    print("Sentiment:", prediction)
```

**Important:** The saved Pipeline expects cleaned text because the notebook performs text cleaning before passing data to TF-IDF. The Streamlit application must apply the same preprocessing function before prediction.

> ⚠️ Only load pickle files generated from trusted sources. Use compatible Python and scikit-learn versions when loading saved models.

---

## 🖥️ Streamlit Web Application

A lightweight Streamlit frontend is used to interact with the trained Stacking Classifier.

### Features

- Simple customer review input.
- One-click sentiment prediction.
- Positive, Negative, and Neutral classification.
- Prediction confidence percentages when supported by the model.
- Sentiment probability visualization.
- Cached model loading using `st.cache_resource`.

### Prediction Workflow

```text
Customer Review
       ↓
Text Preprocessing
       ↓
Saved Stacking Pipeline
       ↓
TF-IDF Feature Extraction
       ↓
Stacking Classifier
       ↓
Predicted Sentiment
       ↓
Streamlit Result Display
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.9 or newer
- Git
- VS Code or Jupyter Notebook

### 1. Clone the Repository

```bash
git clone https://github.com/VISHALGUPTA2507/airline-sentiment-prediction.git

cd airline-sentiment-prediction
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download NLTK Resources

Run this once in Python:

```python
import nltk

nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
```

### 5. Run the Streamlit Application

```bash
python -m streamlit run app.py
```

The application will open at:

**http://localhost:8501**

Press `Ctrl + C` in the terminal to stop the application.

### 6. Train the Model Again (Optional)

Open the notebook:

```text
Airline_Sentiment_Prediction.ipynb
```

Execute all cells to perform preprocessing, model training, evaluation, and model export.

---

## 📁 Repository Structure

```text
Airline-Sentiment-Prediction/
│
├── app.py
│   └── Streamlit prediction application
│
├── Airline_Sentiment_Prediction.ipynb
│   └── Complete NLP and Machine Learning workflow
│
├── Tweets.csv
│   └── Airline sentiment dataset
│
├── airline_sentiment_stacking.pkl
│   └── Trained Stacking Pipeline
│
├── requirements.txt
│   └── Project dependencies
│
├── README.md
│   └── Project documentation
│
├── .gitignore
│
└── LICENSE
```

---

## 🧠 Key Learnings

- **EDA is essential:** Understanding the dataset before training helps identify class imbalance and data-quality issues.
- **Text preprocessing matters:** Cleaning and normalization improve the consistency of text features.
- **TF-IDF for text representation:** Converts customer feedback into numerical features suitable for machine learning.
- **Model comparison:** Different algorithms produce different results on the same dataset.
- **Cross-validation:** Stratified K-Fold helps assess model performance across different data partitions.
- **Hyperparameter tuning:** GridSearchCV helps identify better model configurations.
- **Ensemble learning:** Stacking combines multiple algorithms through a meta-classifier.
- **Pipeline implementation:** Integrating TF-IDF with the classifier simplifies model deployment and avoids train-test vectorizer mismatch.

---

## ⚠️ Limitations

- The dataset contains more negative samples than positive and neutral samples.
- Stopword removal may remove important sentiment information, especially negation words such as "not" and "never".
- Traditional TF-IDF features do not fully understand context, sarcasm, or complex language.
- The model is trained primarily on airline-related tweets and may not generalize to all types of customer reviews.
- The neutral and positive categories have lower recall than the negative category.
- The model produces one sentiment per review, even if the text expresses mixed opinions.
- The reported results come from one stratified train-test split.

---

## 🛣️ Future Improvements

- [ ] Improve sentiment classification for neutral and positive classes.
- [ ] Preserve sentiment-related negation words during preprocessing.
- [ ] Experiment with class weighting and resampling techniques.
- [ ] Implement advanced NLP models such as BERT and DistilBERT.
- [ ] Perform additional feature engineering.
- [ ] Add LIME or SHAP for model explainability.
- [ ] Improve confidence calibration.
- [ ] Deploy the application on Streamlit Community Cloud.
- [ ] Build a REST API using FastAPI.
- [ ] Containerize the application using Docker.
- [ ] Add automated model testing and GitHub Actions CI/CD.

---

## 🛠️ Troubleshooting

| Problem | Solution |
|---|---|
| `FileNotFoundError: Tweets.csv` | Keep the dataset in the notebook's working directory. |
| `FileNotFoundError: airline_sentiment_stacking.pkl` | Generate the model from the notebook and place it beside `app.py`. |
| `ModuleNotFoundError` | Install the required packages using `pip install -r requirements.txt`. |
| NLTK resource error | Download the required NLTK resources. |
| Streamlit command not recognized | Use `python -m streamlit run app.py`. |
| Port already in use | Run Streamlit with `--server.port 8502`. |
| Different prediction results | Verify that the application's preprocessing matches the notebook. |
| Scikit-learn version warning | Regenerate the model using the current environment. |

---

## 🤝 Contributing

Contributions, suggestions, bug reports, and feature requests are welcome.

1. Fork this repository.
2. Create a feature branch:

```bash
git checkout -b feature/your-feature
```

3. Commit your changes:

```bash
git commit -m "Add your feature"
```

4. Push the branch:

```bash
git push origin feature/your-feature
```

5. Open a Pull Request.

---

## 📄 License

This project is licensed under the MIT License. See the [LICENSE](./LICENSE) file for details.

---

## 🙏 Acknowledgements

- Airline sentiment dataset used for the classification task.
- [Python](https://www.python.org/) for programming.
- [Pandas](https://pandas.pydata.org/) and [NumPy](https://numpy.org/) for data manipulation.
- [NLTK](https://www.nltk.org/) for natural language processing.
- [Scikit-learn](https://scikit-learn.org/) for machine learning and model evaluation.
- [Matplotlib](https://matplotlib.org/) and [Seaborn](https://seaborn.pydata.org/) for data visualization.
- [Streamlit](https://streamlit.io/) for web application development.

---

## 👤 Author

**Potta Vishalgupta**

Third-Year Information Technology Student  
Pragati Engineering College

[GitHub](https://github.com/VISHALGUPTA2507) · [LinkedIn](https://linkedin.com/in/vishalgupta-potta-414723329)

---

<div align="center">

⭐ If you found this project useful, please consider giving it a star!

**Built with Python, NLP, and Machine Learning.**

</div>
