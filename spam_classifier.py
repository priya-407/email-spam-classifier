# Email Spam Classifier (Final Fixed Version)

import pandas as pd
import nltk
import string
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

# Download stopwords (only first time)
nltk.download('stopwords')

# Load dataset
data = pd.read_csv("spam.csv", encoding='latin-1')

# Select required columns
data = data[['v1', 'v2']]
data.columns = ['label', 'message']

# Convert labels
data['label'] = data['label'].map({'ham': 0, 'spam': 1})

# ------------------ PREPROCESSING ------------------

def preprocess(text):
    text = text.lower()
    text = ''.join([char for char in text if char not in string.punctuation])
    words = text.split()
    
    # ⚠️ IMPORTANT: do NOT remove stopwords (keeps spam words like "free", "win")
    return " ".join(words)

data['message'] = data['message'].apply(preprocess)

# ------------------ FEATURE EXTRACTION ------------------

vectorizer = TfidfVectorizer(max_features=3000)
X = vectorizer.fit_transform(data['message'])
y = data['label']

# ------------------ TRAIN TEST SPLIT ------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------ MODEL TRAINING ------------------

model = MultinomialNB()
model.fit(X_train, y_train)

# ------------------ EVALUATION ------------------

y_pred = model.predict(X_test)

print("\n✅ Model Evaluation")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ------------------ VISUALIZATION ------------------

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Ham", "Spam"])
disp.plot()
plt.title("Confusion Matrix")
plt.show()

# Bar Chart
data['label'].value_counts().plot(kind='bar')
plt.title("Spam vs Ham Distribution")
plt.xlabel("Label (0 = Ham, 1 = Spam)")
plt.ylabel("Count")
plt.show()

# ------------------ PREDICTION FUNCTION ------------------

def predict_spam(text):
    text = preprocess(text)
    vector = vectorizer.transform([text])
    result = model.predict(vector)
    return "Spam" if result[0] == 1 else "Ham"

# ------------------ USER INPUT ------------------

print("\n🔍 Spam Detection Started (type 'exit' to stop)\n")

while True:
    msg = input("Enter a message: ")
    
    if msg.lower() == 'exit':
        print("👋 Exiting program...")
        break
    
    print("Prediction:", predict_spam(msg))
