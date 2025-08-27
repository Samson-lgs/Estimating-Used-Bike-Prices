"""
Used Bike Price Prediction Model
This module implements various regression models to predict used bike prices
with focus on handling categorical features and non-linear relationships.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder, PolynomialFeatures
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
import xgboost as xgb
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

class BikePricePredictor:
    """
    A comprehensive bike price prediction system with multiple models
    and advanced feature engineering capabilities.
    """
    
    def __init__(self):
        self.models = {}
        self.preprocessor = None
        self.scaler = StandardScaler()
        self.best_model = None
        self.feature_importance = None
        
    def load_data(self, filepath):
        """Load the bike dataset."""
        try:
            self.data = pd.read_csv(filepath)
            print(f"Data loaded successfully. Shape: {self.data.shape}")
            return self.data
        except FileNotFoundError:
            print(f"File {filepath} not found. Please run data_generator.py first.")
            return None
    
    def explore_data(self):
        """Perform exploratory data analysis."""
        if self.data is None:
            print("No data loaded. Please load data first.")
            return
        
        print("\n=== EXPLORATORY DATA ANALYSIS ===")
        print("\nDataset Info:")
        print(self.data.info())
        
        print("\nDataset Description:")
        print(self.data.describe())
        
        print("\nMissing Values:")
        print(self.data.isnull().sum())
        
        print("\nUnique Values in Categorical Features:")
        categorical_features = ['brand', 'category', 'location']
        for feature in categorical_features:
            print(f"{feature}: {self.data[feature].nunique()} unique values")
            print(f"Values: {self.data[feature].unique()[:10]}...")  # Show first 10
        
        # Create visualizations
        self._create_visualizations()
    
    def _create_visualizations(self):
        """Create exploratory data visualizations."""
        plt.style.use('seaborn-v0_8')
        fig, axes = plt.subplots(2, 3, figsize=(20, 12))
        
        # Price distribution
        axes[0, 0].hist(self.data['price'], bins=50, alpha=0.7, color='skyblue')
        axes[0, 0].set_title('Price Distribution')
        axes[0, 0].set_xlabel('Price ($)')
        axes[0, 0].set_ylabel('Frequency')
        
        # Price vs Year
        axes[0, 1].scatter(self.data['year'], self.data['price'], alpha=0.6)
        axes[0, 1].set_title('Price vs Year')
        axes[0, 1].set_xlabel('Year')
        axes[0, 1].set_ylabel('Price ($)')
        
        # Price vs Mileage
        axes[0, 2].scatter(self.data['mileage'], self.data['price'], alpha=0.6)
        axes[0, 2].set_title('Price vs Mileage')
        axes[0, 2].set_xlabel('Mileage')
        axes[0, 2].set_ylabel('Price ($)')
        
        # Price by Brand
        brand_prices = self.data.groupby('brand')['price'].mean().sort_values(ascending=False)
        axes[1, 0].bar(range(len(brand_prices)), brand_prices.values)
        axes[1, 0].set_title('Average Price by Brand')
        axes[1, 0].set_xlabel('Brand')
        axes[1, 0].set_ylabel('Average Price ($)')
        axes[1, 0].set_xticks(range(len(brand_prices)))
        axes[1, 0].set_xticklabels(brand_prices.index, rotation=45)
        
        # Price by Category
        category_prices = self.data.groupby('category')['price'].mean().sort_values(ascending=False)
        axes[1, 1].bar(range(len(category_prices)), category_prices.values, color='lightcoral')
        axes[1, 1].set_title('Average Price by Category')
        axes[1, 1].set_xlabel('Category')
        axes[1, 1].set_ylabel('Average Price ($)')
        axes[1, 1].set_xticks(range(len(category_prices)))
        axes[1, 1].set_xticklabels(category_prices.index, rotation=45)
        
        # Correlation heatmap (numerical features only)
        numerical_features = ['year', 'engine_size', 'mileage', 'condition', 'price']
        correlation_matrix = self.data[numerical_features].corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, ax=axes[1, 2])
        axes[1, 2].set_title('Correlation Matrix')
        
        plt.tight_layout()
        plt.savefig('exploratory_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def prepare_features(self):
        """Prepare features for modeling with advanced feature engineering."""
        if self.data is None:
            print("No data loaded. Please load data first.")
            return
        
        # Create feature engineering
        df = self.data.copy()
        
        # Age feature
        df['age'] = 2024 - df['year']
        
        # Mileage per year
        df['mileage_per_year'] = df['mileage'] / (df['age'] + 1)  # +1 to avoid division by zero
        
        # Engine size categories
        df['engine_category'] = pd.cut(df['engine_size'], 
                                     bins=[0, 300, 600, 1000, float('inf')],
                                     labels=['Small', 'Medium', 'Large', 'XLarge'])
        
        # Price per CC (for feature engineering)
        df['price_per_cc'] = df['price'] / df['engine_size']
        
        # High-end brand indicator
        high_end_brands = ['Ducati', 'BMW', 'Harley-Davidson', 'Triumph']
        df['is_premium_brand'] = df['brand'].isin(high_end_brands).astype(int)
        
        # Feature interactions
        df['brand_category'] = df['brand'] + '_' + df['category']
        
        # Condition categories
        df['condition_category'] = pd.cut(df['condition'], 
                                        bins=[0, 4, 7, 10],
                                        labels=['Poor', 'Good', 'Excellent'])
        
        # Total features count
        df['total_features'] = (df['has_abs'].astype(int) + 
                              df['fuel_injection'].astype(int) + 
                              df['digital_display'].astype(int) + 
                              df['led_lights'].astype(int))
        
        self.engineered_data = df
        print(f"Feature engineering completed. New shape: {df.shape}")
        
        # Prepare X and y
        # Select features for modeling
        feature_columns = [
            'year', 'engine_size', 'mileage', 'condition', 'age', 'mileage_per_year',
            'has_abs', 'fuel_injection', 'digital_display', 'led_lights', 'total_features',
            'is_premium_brand', 'brand', 'category', 'location', 'engine_category', 
            'condition_category'
        ]
        
        X = df[feature_columns]
        y = df['price']
        
        # Identify categorical and numerical columns
        categorical_features = ['brand', 'category', 'location', 'engine_category', 'condition_category']
        numerical_features = [col for col in feature_columns if col not in categorical_features]
        
        # Create preprocessing pipeline
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', StandardScaler(), numerical_features),
                ('cat', OneHotEncoder(drop='first', sparse_output=False), categorical_features)
            ]
        )
        
        return X, y
    
    def train_models(self, X, y):
        """Train multiple regression models."""
        print("\n=== TRAINING MODELS ===")
        
        # Split the data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Store test data for later evaluation
        self.X_test = X_test
        self.y_test = y_test
        
        # Preprocess the data
        X_train_processed = self.preprocessor.fit_transform(X_train)
        X_test_processed = self.preprocessor.transform(X_test)
        
        # Define models
        models = {
            'Linear Regression': LinearRegression(),
            'Ridge Regression': Ridge(alpha=1.0),
            'Lasso Regression': Lasso(alpha=1.0),
            'Elastic Net': ElasticNet(alpha=1.0, l1_ratio=0.5),
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
            'XGBoost': xgb.XGBRegressor(n_estimators=100, random_state=42),
            'LightGBM': lgb.LGBMRegressor(n_estimators=100, random_state=42, verbose=-1),
            'SVR': SVR(kernel='rbf', C=1.0)
        }
        
        # Train and evaluate models
        results = {}
        
        for name, model in models.items():
            print(f"\nTraining {name}...")
            
            # Train model
            model.fit(X_train_processed, y_train)
            
            # Make predictions
            y_pred_train = model.predict(X_train_processed)
            y_pred_test = model.predict(X_test_processed)
            
            # Calculate metrics
            train_r2 = r2_score(y_train, y_pred_train)
            test_r2 = r2_score(y_test, y_pred_test)
            train_mae = mean_absolute_error(y_train, y_pred_train)
            test_mae = mean_absolute_error(y_test, y_pred_test)
            train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
            test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
            
            results[name] = {
                'model': model,
                'train_r2': train_r2,
                'test_r2': test_r2,
                'train_mae': train_mae,
                'test_mae': test_mae,
                'train_rmse': train_rmse,
                'test_rmse': test_rmse,
                'predictions': y_pred_test
            }
            
            print(f"Train R²: {train_r2:.4f}, Test R²: {test_r2:.4f}")
            print(f"Test MAE: ${test_mae:.2f}, Test RMSE: ${test_rmse:.2f}")
        
        self.models = results
        
        # Find best model based on test R²
        best_model_name = max(results.keys(), key=lambda x: results[x]['test_r2'])
        self.best_model = results[best_model_name]['model']
        self.best_model_name = best_model_name
        
        print(f"\nBest model: {best_model_name} (Test R²: {results[best_model_name]['test_r2']:.4f})")
        
        return results
    
    def hyperparameter_tuning(self, X, y):
        """Perform hyperparameter tuning for the best models."""
        print("\n=== HYPERPARAMETER TUNING ===")
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        X_train_processed = self.preprocessor.fit_transform(X_train)
        X_test_processed = self.preprocessor.transform(X_test)
        
        # Define parameter grids for top models
        param_grids = {
            'Random Forest': {
                'n_estimators': [100, 200, 300],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            },
            'XGBoost': {
                'n_estimators': [100, 200, 300],
                'max_depth': [3, 6, 10],
                'learning_rate': [0.01, 0.1, 0.2],
                'subsample': [0.8, 0.9, 1.0]
            },
            'LightGBM': {
                'n_estimators': [100, 200, 300],
                'max_depth': [3, 6, 10],
                'learning_rate': [0.01, 0.1, 0.2],
                'num_leaves': [31, 50, 100]
            }
        }
        
        tuned_models = {}
        
        for model_name, param_grid in param_grids.items():
            print(f"\nTuning {model_name}...")
            
            if model_name == 'Random Forest':
                base_model = RandomForestRegressor(random_state=42)
            elif model_name == 'XGBoost':
                base_model = xgb.XGBRegressor(random_state=42)
            elif model_name == 'LightGBM':
                base_model = lgb.LGBMRegressor(random_state=42, verbose=-1)
            
            # Perform grid search
            grid_search = GridSearchCV(base_model, param_grid, cv=5, 
                                     scoring='r2', n_jobs=-1, verbose=1)
            grid_search.fit(X_train_processed, y_train)
            
            # Evaluate tuned model
            best_model = grid_search.best_estimator_
            y_pred_test = best_model.predict(X_test_processed)
            test_r2 = r2_score(y_test, y_pred_test)
            test_mae = mean_absolute_error(y_test, y_pred_test)
            
            tuned_models[model_name] = {
                'model': best_model,
                'best_params': grid_search.best_params_,
                'test_r2': test_r2,
                'test_mae': test_mae
            }
            
            print(f"Best parameters: {grid_search.best_params_}")
            print(f"Test R²: {test_r2:.4f}, Test MAE: ${test_mae:.2f}")
        
        # Update best model if tuning improved performance
        best_tuned_name = max(tuned_models.keys(), key=lambda x: tuned_models[x]['test_r2'])
        if tuned_models[best_tuned_name]['test_r2'] > self.models[self.best_model_name]['test_r2']:
            self.best_model = tuned_models[best_tuned_name]['model']
            self.best_model_name = f"{best_tuned_name} (Tuned)"
            print(f"\nUpdated best model: {self.best_model_name}")
        
        return tuned_models
    
    def analyze_feature_importance(self):
        """Analyze feature importance for tree-based models."""
        if self.best_model is None:
            print("No model trained yet. Please train models first.")
            return
        
        # Get feature names after preprocessing
        feature_names = []
        
        # Numerical features
        numerical_features = ['year', 'engine_size', 'mileage', 'condition', 'age', 
                            'mileage_per_year', 'has_abs', 'fuel_injection', 
                            'digital_display', 'led_lights', 'total_features', 'is_premium_brand']
        feature_names.extend(numerical_features)
        
        # Categorical features (after one-hot encoding)
        categorical_features = ['brand', 'category', 'location', 'engine_category', 'condition_category']
        for feature in categorical_features:
            unique_values = self.engineered_data[feature].unique()
            feature_names.extend([f"{feature}_{val}" for val in unique_values[1:]])  # Skip first due to drop='first'
        
        # Check if model has feature importance
        if hasattr(self.best_model, 'feature_importances_'):
            importances = self.best_model.feature_importances_
            
            # Create feature importance dataframe
            importance_df = pd.DataFrame({
                'feature': feature_names[:len(importances)],
                'importance': importances
            }).sort_values('importance', ascending=False)
            
            self.feature_importance = importance_df
            
            # Plot feature importance
            plt.figure(figsize=(12, 8))
            top_features = importance_df.head(20)
            plt.barh(range(len(top_features)), top_features['importance'])
            plt.yticks(range(len(top_features)), top_features['feature'])
            plt.xlabel('Feature Importance')
            plt.title(f'Top 20 Feature Importances - {self.best_model_name}')
            plt.gca().invert_yaxis()
            plt.tight_layout()
            plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
            plt.show()
            
            print("\nTop 10 Most Important Features:")
            print(importance_df.head(10))
        else:
            print(f"Model {self.best_model_name} does not have feature importance attribute.")
    
    def evaluate_models(self):
        """Create comprehensive model evaluation."""
        if not self.models:
            print("No models trained yet. Please train models first.")
            return
        
        print("\n=== MODEL EVALUATION SUMMARY ===")
        
        # Create results summary
        results_df = pd.DataFrame({
            'Model': list(self.models.keys()),
            'Train R²': [self.models[name]['train_r2'] for name in self.models.keys()],
            'Test R²': [self.models[name]['test_r2'] for name in self.models.keys()],
            'Test MAE': [self.models[name]['test_mae'] for name in self.models.keys()],
            'Test RMSE': [self.models[name]['test_rmse'] for name in self.models.keys()]
        }).sort_values('Test R²', ascending=False)
        
        print(results_df.round(4))
        
        # Plot model comparison
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # R² comparison
        axes[0].bar(range(len(results_df)), results_df['Test R²'])
        axes[0].set_title('Model Comparison - R² Score')
        axes[0].set_xlabel('Model')
        axes[0].set_ylabel('R² Score')
        axes[0].set_xticks(range(len(results_df)))
        axes[0].set_xticklabels(results_df['Model'], rotation=45)
        
        # MAE comparison
        axes[1].bar(range(len(results_df)), results_df['Test MAE'], color='lightcoral')
        axes[1].set_title('Model Comparison - MAE')
        axes[1].set_xlabel('Model')
        axes[1].set_ylabel('Mean Absolute Error ($)')
        axes[1].set_xticks(range(len(results_df)))
        axes[1].set_xticklabels(results_df['Model'], rotation=45)
        
        # Actual vs Predicted for best model
        best_model_predictions = self.models[self.best_model_name]['predictions']
        axes[2].scatter(self.y_test, best_model_predictions, alpha=0.6)
        axes[2].plot([self.y_test.min(), self.y_test.max()], 
                    [self.y_test.min(), self.y_test.max()], 'r--', lw=2)
        axes[2].set_title(f'Actual vs Predicted - {self.best_model_name}')
        axes[2].set_xlabel('Actual Price ($)')
        axes[2].set_ylabel('Predicted Price ($)')
        
        plt.tight_layout()
        plt.savefig('model_evaluation.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return results_df
    
    def predict_price(self, bike_features):
        """Predict price for a new bike."""
        if self.best_model is None:
            print("No model trained yet. Please train models first.")
            return None
        
        # Convert to DataFrame if it's a dictionary
        if isinstance(bike_features, dict):
            bike_df = pd.DataFrame([bike_features])
        else:
            bike_df = bike_features
        
        # Add engineered features
        bike_df['age'] = 2024 - bike_df['year']
        bike_df['mileage_per_year'] = bike_df['mileage'] / (bike_df['age'] + 1)
        
        # Engine size categories
        bike_df['engine_category'] = pd.cut(bike_df['engine_size'], 
                                          bins=[0, 300, 600, 1000, float('inf')],
                                          labels=['Small', 'Medium', 'Large', 'XLarge'])
        
        # Premium brand indicator
        high_end_brands = ['Ducati', 'BMW', 'Harley-Davidson', 'Triumph']
        bike_df['is_premium_brand'] = bike_df['brand'].isin(high_end_brands).astype(int)
        
        # Condition categories
        bike_df['condition_category'] = pd.cut(bike_df['condition'], 
                                             bins=[0, 4, 7, 10],
                                             labels=['Poor', 'Good', 'Excellent'])
        
        # Total features
        bike_df['total_features'] = (bike_df['has_abs'].astype(int) + 
                                   bike_df['fuel_injection'].astype(int) + 
                                   bike_df['digital_display'].astype(int) + 
                                   bike_df['led_lights'].astype(int))
        
        # Select features for prediction
        feature_columns = [
            'year', 'engine_size', 'mileage', 'condition', 'age', 'mileage_per_year',
            'has_abs', 'fuel_injection', 'digital_display', 'led_lights', 'total_features',
            'is_premium_brand', 'brand', 'category', 'location', 'engine_category', 
            'condition_category'
        ]
        
        X_new = bike_df[feature_columns]
        
        # Preprocess
        X_new_processed = self.preprocessor.transform(X_new)
        
        # Predict
        prediction = self.best_model.predict(X_new_processed)
        
        return prediction[0] if len(prediction) == 1 else prediction

def main():
    """Main function to run the bike price prediction pipeline."""
    predictor = BikePricePredictor()
    
    # Load data
    data = predictor.load_data('used_bikes_dataset.csv')
    if data is None:
        print("Please run data_generator.py first to create the dataset.")
        return
    
    # Explore data
    predictor.explore_data()
    
    # Prepare features
    X, y = predictor.prepare_features()
    
    # Train models
    results = predictor.train_models(X, y)
    
    # Evaluate models
    evaluation = predictor.evaluate_models()
    
    # Hyperparameter tuning
    tuned_results = predictor.hyperparameter_tuning(X, y)
    
    # Analyze feature importance
    predictor.analyze_feature_importance()
    
    # Example prediction
    print("\n=== EXAMPLE PREDICTION ===")
    example_bike = {
        'brand': 'Honda',
        'category': 'Sport',
        'year': 2020,
        'engine_size': 600,
        'mileage': 15000,
        'condition': 8,
        'has_abs': True,
        'fuel_injection': True,
        'digital_display': True,
        'led_lights': False,
        'location': 'California'
    }
    
    predicted_price = predictor.predict_price(example_bike)
    print(f"Predicted price for example bike: ${predicted_price:.2f}")
    print(f"Bike details: {example_bike}")

if __name__ == "__main__":
    main()
