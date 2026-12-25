# Email and SMS Spam Classifier

Paste a message and this Streamlit app tells you whether it looks like spam.

## How it works

1. The message is lowercased and split into words.
2. Punctuation and common words are removed, and the rest are reduced to their stems.
3. A TF-IDF vectoriser turns the words into numbers.
4. A trained scikit-learn model labels the message as spam or not spam.

## Built with

Python, scikit-learn, NLTK, Streamlit

## Run it locally

You need Python 3.11 to 3.13.

```bash
git clone https://github.com/saadrehman04/Email-SMS-Spam-Classifier.git
cd Email-SMS-Spam-Classifier/Email-SMS-Spam-Classifier-master
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
streamlit run app.py
```

## Files

| File | Contents |
| :-- | :-- |
| `app.py` | Streamlit app and text cleaning |
| `model.pkl` | Trained classifier |
| `vectorize.pkl` | Fitted TF-IDF vectoriser |
| `check_models.py` | Checks that both files load correctly |

The training notebook and dataset aren't in the repo.
