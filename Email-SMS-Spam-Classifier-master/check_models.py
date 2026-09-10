# check_models.py
import pickle
import sklearn

print("🔍 Checking model files...")

# Check the model
try:
    model = pickle.load(open("model.pkl", "rb"))
    print(f"Model type: {type(model)}")

    if hasattr(model, 'classes_'):
        print("✅ Model IS fitted")
        print(f"Classes: {model.classes_}")
    else:
        print("❌ Model is NOT fitted - this is the problem!")

except Exception as e:
    print(f"Error loading model: {e}")

# Check the vectorizer
try:
    tfidf = pickle.load(open("vectorize.pkl", "rb"))
    print(f"Vectorizer type: {type(tfidf)}")
    if hasattr(tfidf, 'vocabulary_'):
        print("✅ Vectorizer IS fitted")
    else:
        print("❌ Vectorizer is NOT fitted")
except Exception as e:
    print(f"Error loading vectorizer: {e}")