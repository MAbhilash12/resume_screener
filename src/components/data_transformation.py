import pandas as pd
import re
import nltk
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer

nltk.download('stopwords')
from nltk.corpus import stopwords

class DataTransformation:
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))

    def clean_text(self, text):
        text = re.sub(r'[^a-zA-Z]', ' ', text)
        text = text.lower()
        text = text.split()
        text = [word for word in text if word not in self.stop_words]
        return " ".join(text)

    def initiate_transformation(self, train_path, test_path):
        train_df = pd.read_csv(train_path)
        test_df = pd.read_csv(test_path)

        train_df['cleaned_resume'] = train_df['Resume'].apply(self.clean_text)
        test_df['cleaned_resume'] = test_df['Resume'].apply(self.clean_text)

        tfidf = TfidfVectorizer(max_features=5000)

        X_train = tfidf.fit_transform(train_df['cleaned_resume']).toarray()
        X_test = tfidf.transform(test_df['cleaned_resume']).toarray()

        y_train = train_df['Category']
        y_test = test_df['Category']

        with open("artifacts/tfidf.pkl", "wb") as f:
            pickle.dump(tfidf, f)

        return X_train, X_test, y_train, y_test