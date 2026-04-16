"""
HR Analytics Employee Attrition - Machine Learning Model
Random Forest Classifier for predicting employee attrition.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import os
import warnings
warnings.filterwarnings('ignore')


class AttritionModel:
    """Random Forest model for employee attrition prediction."""

    def __init__(self):
        self.model = None
        self.label_encoders = {}
        self.feature_columns = []
        self.accuracy = 0
        self.report = {}
        self.confusion = None
        self.feature_importance = {}

    def load_data(self):
        """Load and return the HR dataset."""
        csv_path = os.path.join(os.path.dirname(__file__), 'WA_Fn-UseC_-HR-Employee-Attrition.csv')
        df = pd.read_csv(csv_path)
        return df

    def preprocess(self, df):
        """Preprocess the dataset for model training."""
        # Drop columns that don't add value
        drop_cols = ['EmployeeCount', 'EmployeeNumber', 'Over18', 'StandardHours']
        df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors='ignore')

        # Encode categorical variables
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()

        for col in categorical_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            self.label_encoders[col] = le

        return df

    def train(self):
        """Train the Random Forest model."""
        df = self.load_data()
        df = self.preprocess(df)

        # Split features and target
        X = df.drop('Attrition', axis=1)
        y = df['Attrition']

        self.feature_columns = X.columns.tolist()

        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # Train Random Forest
        self.model = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        self.model.fit(X_train, y_train)

        # Evaluate
        y_pred = self.model.predict(X_test)
        self.accuracy = accuracy_score(y_test, y_pred)
        self.report = classification_report(y_test, y_pred, output_dict=True)
        self.confusion = confusion_matrix(y_test, y_pred).tolist()

        # Feature importance
        importances = self.model.feature_importances_
        indices = np.argsort(importances)[::-1]
        self.feature_importance = {
            self.feature_columns[i]: round(float(importances[i]), 4)
            for i in indices[:15]
        }

        return self.accuracy

    def predict(self, input_data: dict):
        """
        Predict attrition for a single employee.

        Args:
            input_data: dict with employee features

        Returns:
            dict with prediction and probability
        """
        if self.model is None:
            self.train()

        # Build feature vector
        features = {}
        for col in self.feature_columns:
            if col in input_data:
                val = input_data[col]
                # Encode categorical
                if col in self.label_encoders:
                    le = self.label_encoders[col]
                    if val in le.classes_:
                        val = le.transform([val])[0]
                    else:
                        val = 0
                features[col] = val
            else:
                features[col] = 0

        X = pd.DataFrame([features])
        prediction = self.model.predict(X)[0]
        probability = self.model.predict_proba(X)[0]

        # Decode prediction
        if 'Attrition' in self.label_encoders:
            le = self.label_encoders['Attrition']
            pred_label = le.inverse_transform([prediction])[0]
        else:
            pred_label = 'Yes' if prediction == 1 else 'No'

        return {
            'prediction': pred_label,
            'probability_stay': round(float(probability[0]) * 100, 2),
            'probability_leave': round(float(probability[1]) * 100, 2) if len(probability) > 1 else 0
        }

    def get_metrics(self):
        """Return model performance metrics."""
        if self.model is None:
            self.train()

        return {
            'accuracy': round(self.accuracy * 100, 2),
            'precision': round(self.report.get('weighted avg', {}).get('precision', 0) * 100),
            'recall': round(self.report.get('weighted avg', {}).get('recall', 0) * 100),
            'report': self.report,
            'confusion_matrix': self.confusion,
            'feature_importance': self.feature_importance
        }
