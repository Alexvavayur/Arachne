
import joblib
import numpy as np


MODEL_PATH = "models/accountguard_model.pkl"


CLASS_NAMES = {
    0: "Обычная активность",
    1: "Password Spraying",
    2: "Credential Stuffing",
    3: "Необычная активность"
}


class RiskAnalyser:

    def __init__(self, model_path=MODEL_PATH):
        # Загружаем обученную модель
        self.bundle = joblib.load(model_path)

        self.model = self.bundle["model"]
        self.feature_columns = self.bundle["feature_columns"]

    def analyse(self, features):
        """
        Принимает словарь признаков одной группы событий.
        Возвращает оценки принадлежности к каждому классу.
        """

        values = [
            features[column]
            for column in self.feature_columns
        ]

        X = np.array([values], dtype=float)

        probabilities = self.model.predict_proba(X)[0]

        result = {}

        for class_id, probability in zip(
            self.model.classes_,
            probabilities
        ):
            class_id = int(class_id)

            class_name = CLASS_NAMES[class_id]

            result[class_name] = round(
                float(probability) * 100,
                2
            )

        most_likely = max(
            result,
            key=result.get
        )

        return {
            "probabilities": result,
            "most_likely": most_likely
        }
