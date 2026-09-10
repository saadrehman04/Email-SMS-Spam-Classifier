# quick_fix.py
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import pandas as pd


def quick_fix_models():
    print(" Training new models with sample data...")

    # Create sample data
    data = {
        'transformed_text': [
            'winner free gift card click',
            'urgent account verify',
            'meet lunch tomorrow',
            'package deliver',
            'claim free iphone',
            'meet pm conference room'
        ],
        'target': [1, 1, 0, 0, 1, 0]  # 1=spam, 0=ham
    }
    df = pd.DataFrame(data)

    # Your exact training pipeline
    tfidf = TfidfVectorizer(max_features=3000)
    x = tfidf.fit_transform(df["transformed_text"]).toarray()
    y = df["target"].values

    mnb = MultinomialNB()
    mnb.fit(x, y)

    # Save properly trained models
    pickle.dump(tfidf, open("vectorize.pkl", "wb"))
    pickle.dump(mnb, open("model.pkl", "wb"))

    print("✅ Models trained and saved successfully!")
    print(f"Model classes: {mnb.classes_}")


if __name__ == "__main__":
    quick_fix_models()