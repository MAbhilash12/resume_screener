from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer

class TrainingPipeline:
    def run_pipeline(self):
        ingestion = DataIngestion()
        train_path, test_path = ingestion.initiate_data_ingestion()

        transformation = DataTransformation()
        X_train, X_test, y_train, y_test = transformation.initiate_transformation(train_path, test_path)

        trainer = ModelTrainer()
        acc = trainer.initiate_model_training(X_train, X_test, y_train, y_test)

        print("Training Completed. Accuracy:", acc)


if __name__ == "__main__":
    pipeline = TrainingPipeline()
    pipeline.run_pipeline()