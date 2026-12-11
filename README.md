# Sentiment Analysis (TF-IDF + Logistic Regression)

A text sentiment classifier that labels social media posts and reviews as **Negative**, **Neutral** or **Positive**. It uses classical NLP and machine learning (NLTK preprocessing, TF-IDF features, Logistic Regression) and includes a small Gradio web app for trying it out.

## Features

- Text preprocessing: lowercasing, URL/mention/hashtag/symbol removal, stop-word removal (keeps *not*, *no*, *nor* so negation is preserved) and lemmatization with NLTK
- Feature extraction with TF-IDF (unigrams and bigrams, up to 10,000 features)
- Classification with Logistic Regression
- Evaluation with accuracy, weighted F1 and a per-class classification report
- Gradio web interface for live predictions
- Input validation and error handling (empty text, non-text input, very long text, text with nothing meaningful left)
- Trained model and vectorizer saved with joblib for reuse

## Dataset

[`cardiffnlp/tweet_eval`](https://huggingface.co/datasets/cardiffnlp/tweet_eval) (sentiment configuration), loaded with the Hugging Face `datasets` library.

| Split | Rows |
|---|---|
| Train | 45,615 |
| Validation | 2,000 |
| Test | 12,284 |

Labels: `0` = Negative, `1` = Neutral, `2` = Positive.

## Project structure

```
sentiment-analysis/
├── Sentiment_Analysis_final_project.ipynb      # full project notebook
├── README.md
├── requirements.txt
├── .gitignore
├── sentiment_model.pkl                         # trained Logistic Regression model
├── tfidf_vectorizer.pkl                        # fitted TF-IDF vectorizer
└── Screenshots/
```

## Setup

1. Clone the repository and open the folder:
   ```bash
   git clone https://github.com/Kavyakadimella5825/sentiment-analysis.git
   cd sentiment-analysis
   ```
2. (Optional) create a virtual environment, then install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Start Jupyter and open the notebook:
   ```bash
   jupyter notebook
   ```
4. Select **Kernel -> Restart & Run All**. The first run downloads the dataset and the NLTK word lists (stopwords, wordnet), so an internet connection is needed.

## How to run the app

The last part of the notebook starts the Gradio app. After running that cell, open the local link it prints:

```
http://127.0.0.1:7860
```

Type a post or review and click **Submit** to see the predicted sentiment.

## How it works

1. **Clean:** lowercase, remove URLs, @mentions, `#` and special characters
2. **Preprocess:** remove stop-words and lemmatize each word
3. **Vectorize:** convert text to TF-IDF features
4. **Predict:** Logistic Regression outputs Negative, Neutral or Positive

## Results

| Metric | Validation | Test |
|---|---|---|
| Accuracy | 0.6655 | 0.5885 |
| Weighted F1 | 0.66 | 0.5803 |

Test set classification report:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Negative | 0.66 | 0.40 | 0.50 |
| Neutral | 0.59 | 0.72 | 0.65 |
| Positive | 0.51 | 0.57 | 0.54 |

## Screenshots

### Predictions

| Positive | Negative | Neutral |
|---|---|---|
| ![Positive](Screenshots/positive.png) | ![Negative](Screenshots/negative.png) | ![Neutral](Screenshots/neutral.png) |

### Model results
![Model results](Screenshots/results.png)

### Edge-case tests
![Edge case tests](Screenshots/edge_case_tests.png)

## Testing

The project was tested with normal and edge cases using a test cell in the notebook. Cases covered:

- Normal: clearly positive, negative and neutral sentences
- Negation ("not good at all") and mixed case
- Empty string and whitespace-only input
- Emojis only, URL only, numbers only, special characters only
- @mentions and hashtags
- Very long text (truncated to 1,000 characters)
- Non-text input (`None`, numbers)

Invalid or empty input returns a clear message instead of crashing. See `Screenshots/edge_case_tests.png` for the output.

## Using the saved model

```python
import joblib

model = joblib.load("sentiment_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")
```

Apply the same cleaning and preprocessing steps from the notebook before calling `tfidf.transform([...])` and `model.predict(...)`.

## Limitations

- Test accuracy is about 59%, which is typical for a classical TF-IDF model on this 3-class dataset.
- Recall for the Negative class is low (0.40), so some negative posts are labelled Neutral or Positive.
- Sarcasm, slang and very short text are hard for a bag-of-words model.
- Emojis are removed during cleaning, so their sentiment is not used.
- Trained on tweets, so accuracy on other kinds of text (for example long product reviews) may be lower.

## Possible improvements

- Compare Logistic Regression with a Linear SVM
- Keep emojis and emoticons as features
- Handle class imbalance (for example `class_weight="balanced"`)
- Try a transformer model such as BERT or RoBERTa

## Tech stack

Python, Jupyter, pandas, NumPy, NLTK, scikit-learn, Hugging Face `datasets`, Gradio, joblib

## Author

[Kavyakadimella5825](https://github.com/Kavyakadimella5825)
