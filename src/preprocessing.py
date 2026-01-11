import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder, PolynomialFeatures
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif
import warnings
warnings.filterwarnings('ignore')


class DataPreprocessor:
    """Complete preprocessing pipeline for ML models"""
    
    def __init__(self, target_column=None):
        self.target_column = target_column
        self.scalers = {}
        self.encoders = {}
        self.imputers = {}
        self.feature_names = None
        self.categorical_features = None
        self.numerical_features = None
        
    def fit_transform(self, df, is_training=True):
        """Fit and transform data"""
        df = df.copy()
        
        # Step 1: Separate features and target
        if self.target_column and self.target_column in df.columns:
            y = df[self.target_column]
            X = df.drop(columns=[self.target_column])
        else:
            X = df
            y = None
        
        # Step 2: Identify feature types
        if is_training:
            self.categorical_features = X.select_dtypes(include=['object']).columns.tolist()
            self.numerical_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
        
        # Step 3: Handle missing values
        X = self._handle_missing_values(X, is_training)
        
        # Step 4: Feature Engineering
        X = self._create_features(X, is_training)
        
        # Step 5: Encode categorical variables
        X = self._encode_categorical(X, is_training)
        
        # Step 6: Scale numerical features
        X = self._scale_features(X, is_training)
        
        # Step 7: Handle outliers
        X = self._handle_outliers(X)
        
        self.feature_names = X.columns.tolist()
        
        return X, y
    
    def transform(self, df):
        """Transform data using fitted parameters"""
        return self.fit_transform(df, is_training=False)
    
    def _handle_missing_values(self, X, is_training):
        """Impute missing values"""
        X_copy = X.copy()
        
        for col in self.numerical_features:
            if col in X.columns:
                if is_training:
                    self.imputers[col] = SimpleImputer(strategy='median')
                    X_copy[col] = self.imputers[col].fit_transform(X_copy[[col]]).ravel()
                else:
                    if col in self.imputers:
                        X_copy[col] = self.imputers[col].transform(X_copy[[col]]).ravel()
        
        for col in self.categorical_features:
            if col in X.columns:
                if is_training:
                    self.imputers[f"{col}_cat"] = SimpleImputer(strategy='most_frequent')
                    X_copy[col] = self.imputers[f"{col}_cat"].fit_transform(X_copy[[col]]).ravel()
                else:
                    if f"{col}_cat" in self.imputers:
                        X_copy[col] = self.imputers[f"{col}_cat"].transform(X_copy[[col]]).ravel()
        
        return X_copy
    
    def _create_features(self, X, is_training):
        """Create new features from existing ones"""
        X_copy = X.copy()
        
        # Create polynomial features for numerical columns (top 3)
        if is_training and len(self.numerical_features) > 0:
            top_cols = self.numerical_features[:min(3, len(self.numerical_features))]
            for col in top_cols:
                X_copy[f"{col}_squared"] = X_copy[col] ** 2
                X_copy[f"{col}_sqrt"] = np.sqrt(np.abs(X_copy[col]))
        
        # Create interaction features
        if len(self.numerical_features) >= 2:
            for i in range(min(2, len(self.numerical_features))):
                for j in range(i+1, min(3, len(self.numerical_features))):
                    col1, col2 = self.numerical_features[i], self.numerical_features[j]
                    X_copy[f"{col1}_x_{col2}"] = X_copy[col1] * X_copy[col2]
                    X_copy[f"{col1}_div_{col2}"] = np.divide(X_copy[col1], X_copy[col2].replace(0, 1e-8))
        
        return X_copy
    
    def _encode_categorical(self, X, is_training):
        """Encode categorical variables"""
        X_copy = X.copy()
        
        for col in self.categorical_features:
            if col in X.columns:
                if is_training:
                    self.encoders[col] = LabelEncoder()
                    X_copy[col] = self.encoders[col].fit_transform(X_copy[col].astype(str))
                else:
                    if col in self.encoders:
                        X_copy[col] = self.encoders[col].transform(X_copy[col].astype(str))
        
        return X_copy
    
    def _scale_features(self, X, is_training):
        """Scale numerical features"""
        X_copy = X.copy()
        
        # Get current numerical columns after transformations
        current_numerical = X_copy.select_dtypes(include=['int64', 'float64']).columns.tolist()
        
        if is_training:
            self.scalers['standard'] = StandardScaler()
            X_copy[current_numerical] = self.scalers['standard'].fit_transform(X_copy[current_numerical])
        else:
            if 'standard' in self.scalers:
                X_copy[current_numerical] = self.scalers['standard'].transform(X_copy[current_numerical])
        
        return X_copy
    
    def _handle_outliers(self, X):
        """Handle outliers using IQR method"""
        X_copy = X.copy()
        
        numerical_cols = X_copy.select_dtypes(include=['int64', 'float64']).columns.tolist()
        
        for col in numerical_cols:
            Q1 = X_copy[col].quantile(0.25)
            Q3 = X_copy[col].quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            X_copy[col] = X_copy[col].clip(lower=lower_bound, upper=upper_bound)
        
        return X_copy
