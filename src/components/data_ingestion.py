import pandas as pd
import os
from sklearn.model_selection import train_test_split

class DataIngestion:
    def __init__(self):
        self.raw_data_path = "notebook/data/resume_dataset.csv"
        self.train_path = "artifacts/train.csv"
        self.test_path = "artifacts/test.csv"

    def initiate_data_ingestion(self):
        df = pd.read_csv(self.raw_data_path)

        train_set, test_set = train_test_split(df, test_size=0.2, random_state=42)

        os.makedirs("artifacts", exist_ok=True)

        train_set.to_csv(self.train_path, index=False)
        test_set.to_csv(self.test_path, index=False)

        return self.train_path, self.test_path