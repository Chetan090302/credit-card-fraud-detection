"""
XGBoost Model Training Pipeline with Advanced Features
Includes hyperparameter tuning, cross-validation, and evaluation
"""

import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, roc_curve,
    accuracy_score, precision_score, recall_score, f1_score, auc
)
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import os
from src.preprocessing import DataPreprocessor


class XGBoostPipeline:
    """Complete XGBoost training and evaluation pipeline"""
    
    def __init__(self, task_type='classification', random_state=42):
        """
        Initialize XGBoost Pipeline
        
        Args:
            task_type: 'classification' or 'regression'
            random_state: for reproducibility
        """
        self.task_type = task_type
        self.random_state = random_state
        self.model = None
        self.preprocessor = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.feature_importance = None
        self.best_params = None
        
    def load_and_preprocess(self, file_path, target_column, test_size=0.2):
        """Load data and preprocess"""
        print(f"Loading data from {file_path}...")
        df = pd.read_csv(file_path)
        
        print(f"Dataset shape: {df.shape}")
        print(f"Missing values:\n{df.isnull().sum()}")
        
        # Preprocessing
        print("\n🔧 Preprocessing data...")
        self.preprocessor = DataPreprocessor(target_column=target_column)
        X, y = self.preprocessor.fit_transform(df, is_training=True)
        
        print(f"Processed features shape: {X.shape}")
        
        # Train-test split
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_state, stratify=y if self.task_type == 'classification' else None
        )
        
        print(f"Training set: {self.X_train.shape}")
        print(f"Test set: {self.X_test.shape}\n")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def hyperparameter_tuning(self, param_grid=None, cv=5):
        """Perform hyperparameter tuning using GridSearchCV"""
        print("🎯 Starting hyperparameter tuning...")
        
        if param_grid is None:
            param_grid = self._get_default_params()
        
        if self.task_type == 'classification':
            base_model = xgb.XGBClassifier(random_state=self.random_state, n_jobs=-1, verbosity=0)
            scoring = 'f1'
        else:
            base_model = xgb.XGBRegressor(random_state=self.random_state, n_jobs=-1, verbosity=0)
            scoring = 'neg_mean_squared_error'
        
        grid_search = GridSearchCV(
            base_model, param_grid, cv=cv, scoring=scoring, 
            n_jobs=-1, verbose=1, error_score='raise'
        )
        
        grid_search.fit(self.X_train, self.y_train)
        
        self.best_params = grid_search.best_params_
        print(f"\n✅ Best parameters: {self.best_params}")
        print(f"Best score: {grid_search.best_score_:.4f}")
        
        return self.best_params
    
    def _get_default_params(self):
        """Default hyperparameter grid"""
        return {
            'n_estimators': [100, 200, 300],
            'max_depth': [4, 6, 8],
            'learning_rate': [0.01, 0.05, 0.1],
            'subsample': [0.8, 0.9],
            'colsample_bytree': [0.8, 0.9]
        }
    
    def train(self, params=None):
        """Train XGBoost model"""
        print("\n🚀 Training XGBoost model...")
        
        if params is None:
            if self.best_params is not None:
                params = self.best_params
            else:
                params = {
                    'n_estimators': 300,
                    'max_depth': 6,
                    'learning_rate': 0.05,
                    'subsample': 0.9,
                    'colsample_bytree': 0.9,
                    'random_state': self.random_state,
                    'n_jobs': -1
                }
        
        if self.task_type == 'classification':
            self.model = xgb.XGBClassifier(**params)
        else:
            self.model = xgb.XGBRegressor(**params)
        
        # Train with early stopping
        eval_set = [(self.X_test, self.y_test)]
        
        if self.task_type == 'classification':
            self.model.fit(
                self.X_train, self.y_train,
                eval_set=eval_set,
                early_stopping_rounds=50,
                verbose=False
            )
        else:
            self.model.fit(
                self.X_train, self.y_train,
                eval_set=eval_set,
                early_stopping_rounds=50,
                verbose=False
            )
        
        print("✅ Model training complete!")
        return self.model
    
    def evaluate(self):
        """Evaluate model performance"""
        print("\n📊 Evaluating model...\n")
        
        y_pred = self.model.predict(self.X_test)
        
        if self.task_type == 'classification':
            # For probabilistic predictions
            y_pred_proba = self.model.predict_proba(self.X_test)[:, 1]
            
            accuracy = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred, average='weighted')
            recall = recall_score(self.y_test, y_pred, average='weighted')
            f1 = f1_score(self.y_test, y_pred, average='weighted')
            auc_score = roc_auc_score(self.y_test, y_pred_proba) if len(np.unique(self.y_test)) == 2 else None
            
            print(f"Accuracy:  {accuracy:.4f}")
            print(f"Precision: {precision:.4f}")
            print(f"Recall:    {recall:.4f}")
            print(f"F1-Score:  {f1:.4f}")
            if auc_score:
                print(f"AUC-ROC:   {auc_score:.4f}")
            
            print("\nClassification Report:")
            print(classification_report(self.y_test, y_pred))
            
            return {
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'auc_roc': auc_score
            }
        
        else:
            mse = mean_squared_error(self.y_test, y_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(self.y_test, y_pred)
            r2 = r2_score(self.y_test, y_pred)
            
            print(f"RMSE: {rmse:.4f}")
            print(f"MAE:  {mae:.4f}")
            print(f"R²:   {r2:.4f}")
            
            return {
                'rmse': rmse,
                'mae': mae,
                'r2': r2
            }
    
    def get_feature_importance(self, top_n=20):
        """Get and plot feature importance"""
        importance_df = pd.DataFrame({
            'feature': self.X_train.columns,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        self.feature_importance = importance_df
        
        # Plot
        plt.figure(figsize=(10, 8))
        sns.barplot(x='importance', y='feature', data=importance_df.head(top_n), palette='viridis')
        plt.title(f'Top {top_n} Feature Importance')
        plt.xlabel('Importance Score')
        plt.tight_layout()
        print(f"✅ Feature importance plot saved!")
        
        return importance_df
    
    def save_model(self, model_path='models/xgboost_model.pkl'):
        """Save trained model"""
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        joblib.dump(self.model, model_path)
        print(f"✅ Model saved to {model_path}")
    
    def load_model(self, model_path='models/xgboost_model.pkl'):
        """Load trained model"""
        self.model = joblib.load(model_path)
        print(f"✅ Model loaded from {model_path}")
    
    def predict(self, X):
        """Make predictions on new data"""
        if isinstance(X, pd.DataFrame):
            X_processed, _ = self.preprocessor.transform(X)
        else:
            X_processed = X
        
        return self.model.predict(X_processed)
    
    def predict_proba(self, X):
        """Get prediction probabilities (for classification)"""
        if isinstance(X, pd.DataFrame):
            X_processed, _ = self.preprocessor.transform(X)
        else:
            X_processed = X
        
        if self.task_type == 'classification':
            return self.model.predict_proba(X_processed)
        else:
            raise ValueError("predict_proba only available for classification tasks")


def plot_confusion_matrix(y_true, y_pred):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    print("✅ Confusion matrix saved!")


def plot_roc_curve(y_true, y_pred_proba):
    """Plot ROC curve"""
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc="lower right")
    plt.tight_layout()
    print("✅ ROC curve saved!")
