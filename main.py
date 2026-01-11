"""
Hello Main Training Script - Credit Card Fraud Detection
Download dataset from: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Run: python main.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from src.model import XGBoostPipeline, plot_confusion_matrix, plot_roc_curve
import pandas as pd
import numpy as np


def main():
    """Main execution pipeline"""
    
    print("="*60)
    print("🎯 XGBoost Credit Card Fraud Detection Model")
    print("="*60)
    
    # Configuration
    DATASET_PATH = '/Users/jettychetan/Desktop/birirection lstm stock price/Automatic_Speech_Recognition/creditcard.csv'
    TARGET_COLUMN = 'Class'  # 0: Legitimate, 1: Fraud
    TASK_TYPE = 'classification'
    TEST_SIZE = 0.2
    
    # Check if dataset exists
    if not os.path.exists(DATASET_PATH):
        print("\n❌ Dataset not found!")
        print(f"📥 Download from: https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud")
        print(f"📁 Place the 'creditcard.csv' file in the 'data/' folder")
        print(f"   Expected path: {DATASET_PATH}")
        return
    
    # Initialize pipeline
    pipeline = XGBoostPipeline(task_type=TASK_TYPE, random_state=42)
    
    # Step 1: Load and preprocess
    print("\n" + "="*60)
    print("STEP 1: DATA LOADING & PREPROCESSING")
    print("="*60)
    X_train, X_test, y_train, y_test = pipeline.load_and_preprocess(
        DATASET_PATH, 
        target_column=TARGET_COLUMN,
        test_size=TEST_SIZE
    )
    
    # Step 2: Hyperparameter Tuning (Optional - takes time)
    print("\n" + "="*60)
    print("STEP 2: HYPERPARAMETER TUNING (Optional)")
    print("="*60)
    print("⏭️  Skipping tuning - using optimized default parameters")
    print("💡 To enable tuning, uncomment the tuning code below")
    
    # Uncomment to perform tuning (takes ~5-10 minutes on large datasets)
    # custom_params = {
    #     'n_estimators': [200, 300],
    #     'max_depth': [5, 6, 7],
    #     'learning_rate': [0.01, 0.05],
    #     'subsample': [0.8, 0.9],
    #     'colsample_bytree': [0.8, 0.9]
    # }
    # pipeline.hyperparameter_tuning(param_grid=custom_params, cv=5)
    
    # Step 3: Train model
    print("\n" + "="*60)
    print("STEP 3: MODEL TRAINING")
    print("="*60)
    model = pipeline.train(params={
        'n_estimators': 300,
        'max_depth': 6,
        'learning_rate': 0.05,
        'subsample': 0.9,
        'colsample_bytree': 0.9,
        'random_state': 42,
        'n_jobs': -1,
        'scale_pos_weight': (y_train == 0).sum() / (y_train == 1).sum()  # Handle class imbalance
    })
    
    # Step 4: Evaluate
    print("\n" + "="*60)
    print("STEP 4: MODEL EVALUATION")
    print("="*60)
    metrics = pipeline.evaluate()
    
    # Step 5: Feature Importance
    print("\n" + "="*60)
    print("STEP 5: FEATURE IMPORTANCE")
    print("="*60)
    importance_df = pipeline.get_feature_importance(top_n=20)
    print("\nTop 10 Important Features:")
    print(importance_df.head(10).to_string())
    
    # Step 6: Generate visualizations
    print("\n" + "="*60)
    print("STEP 6: GENERATING VISUALIZATIONS")
    print("="*60)
    
    y_pred = pipeline.model.predict(pipeline.X_test)
    y_pred_proba = pipeline.model.predict_proba(pipeline.X_test)[:, 1]
    
    plot_confusion_matrix(pipeline.y_test, y_pred)
    plot_roc_curve(pipeline.y_test, y_pred_proba)
    
    # Step 7: Save model
    print("\n" + "="*60)
    print("STEP 7: SAVING MODEL")
    print("="*60)
    pipeline.save_model('models/xgboost_fraud_detector.pkl')
    
    # Summary
    print("\n" + "="*60)
    print("✅ TRAINING COMPLETE!")
    print("="*60)
    print("\n📊 Results Summary:")
    print(f"  • Training samples: {len(X_train)}")
    print(f"  • Test samples: {len(X_test)}")
    print(f"  • Total features: {X_train.shape[1]}")
    print(f"  • Accuracy: {metrics['accuracy']:.4f}")
    print(f"  • F1-Score: {metrics['f1']:.4f}")
    print(f"  • AUC-ROC: {metrics['auc_roc']:.4f}")
    print(f"\n📁 Outputs saved:")
    print(f"  • Model: models/xgboost_fraud_detector.pkl")
    print("="*60 + "\n")


def predict_example():
    """Example: Make predictions on new data"""
    print("\n" + "="*60)
    print("EXAMPLE: MAKING PREDICTIONS")
    print("="*60)
    
    # Load trained pipeline
    pipeline = XGBoostPipeline(task_type='classification')
    pipeline.load_model('models/xgboost_fraud_detector.pkl')
    
    # Load and preprocess new data
    DATASET_PATH = 'data/creditcard.csv'
    df = pd.read_csv(DATASET_PATH).head(10)
    
    # Make predictions
    predictions = pipeline.predict(df.drop('Class', axis=1))
    probabilities = pipeline.predict_proba(df.drop('Class', axis=1))
    
    print("\nSample Predictions:")
    for i in range(len(predictions)):
        print(f"Transaction {i+1}: {'🚨 FRAUD' if predictions[i] == 1 else '✅ Legitimate'} (Confidence: {max(probabilities[i]):.2%})")


if __name__ == "__main__":
    main()
    # Uncomment to test predictions:
    # predict_example()
