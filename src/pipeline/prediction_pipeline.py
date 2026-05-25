import pickle
from src.matching.similarity import calculate_similarity

class PredictionPipeline:
    def __init__(self):
        self.model = pickle.load(open("artifacts/model.pkl", "rb"))
        self.tfidf = pickle.load(open("artifacts/tfidf.pkl", "rb"))

    def predict(self, resume_text, jd_text):
        resume_vec = self.tfidf.transform([resume_text])
        jd_vec = self.tfidf.transform([jd_text])

        role = self.model.predict(resume_vec)[0]

        similarity_score = calculate_similarity(resume_vec, jd_vec)

        return role, similarity_score