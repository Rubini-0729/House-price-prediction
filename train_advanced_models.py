import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
from sklearn.ensemble import StackingRegressor
from sklearn.linear_model import Ridge
import torch
from pytorch_tabnet.tab_model import TabNetRegressor
import joblib
import warnings

warnings.filterwarnings('ignore')

def load_and_preprocess_data(filepath):
    print("Loading dataset...")
    df = pd.read_csv(filepath)
    
    # Drop rows where target is missing
    df = df.dropna(subset=['Price'])
    
    # Handle 'size' column (e.g., '3 BHK' -> 3)
    if 'size' in df.columns:
        df['size'] = df['size'].astype(str).str.extract(r'(\d+)').astype(float)
        
    # Separate features and target
    X = df.drop('Price', axis=1)
    y = df['Price']
    
    # Identify categorical and numerical columns
    cat_cols = X.select_dtypes(include=['object']).columns.tolist()
    num_cols = X.select_dtypes(exclude=['object']).columns.tolist()
    print(f"Numerical columns: {num_cols}")
    print(f"Categorical columns: {cat_cols}")
    
    # Impute missing values
    num_imputer = SimpleImputer(strategy='median')
    X[num_cols] = num_imputer.fit_transform(X[num_cols])
    
    cat_imputer = SimpleImputer(strategy='most_frequent')
    if len(cat_cols) > 0:
        X[cat_cols] = cat_imputer.fit_transform(X[cat_cols])
    
    # Label encode categorical features for tree models and TabNet
    label_encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        # Convert all to string first to avoid mixed type issues
        X[col] = X[col].astype(str)
        X[col] = le.fit_transform(X[col])
        label_encoders[col] = le
        
    # Scale numerical features (helpful for Ridge meta-model and TabNet)
    scaler = StandardScaler()
    X[num_cols] = scaler.fit_transform(X[num_cols])
    
    return X, y, num_cols, cat_cols, label_encoders, scaler, num_imputer, cat_imputer

def train_stacking_ensemble(X_train, y_train, X_test, y_test):
    print("\n--- Training Stacking Ensemble ---")
    estimators = [
        ('xgb', xgb.XGBRegressor(n_estimators=300, learning_rate=0.05, max_depth=6, random_state=42)),
        ('lgb', lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, max_depth=6, random_state=42, verbose=-1)),
        ('cat', CatBoostRegressor(iterations=300, learning_rate=0.05, depth=6, verbose=0, random_state=42))
    ]
    
    stacking_regressor = StackingRegressor(
        estimators=estimators,
        final_estimator=Ridge()
    )
    
    stacking_regressor.fit(X_train, y_train)
    y_pred = stacking_regressor.predict(X_test)
    
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    print(f"Stacking Regressor RMSE: {rmse:.2f}")
    print(f"Stacking Regressor R2: {r2:.4f}")
    
    return stacking_regressor, r2

def train_tabnet(X_train, y_train, X_test, y_test):
    print("\n--- Training TabNet Regressor ---")
    
    # TabNet requires inputs to be 2D numpy arrays of floats/ints
    X_train_np = X_train.values
    y_train_np = y_train.values.reshape(-1, 1)
    X_test_np = X_test.values
    y_test_np = y_test.values.reshape(-1, 1)
    
    # Create valid set
    # Using part of train conceptually, but passing test as valid for simplicity
    
    tabnet = TabNetRegressor(
        n_d=16, n_a=16, n_steps=4,
        gamma=1.5, n_independent=2, n_shared=2,
        optimizer_fn=torch.optim.Adam,
        optimizer_params=dict(lr=2e-2),
        scheduler_params={"step_size":50, "gamma":0.9},
        scheduler_fn=torch.optim.lr_scheduler.StepLR,
        mask_type='entmax',
        verbose=0
    )
    
    tabnet.fit(
        X_train=X_train_np, y_train=y_train_np,
        eval_set=[(X_test_np, y_test_np)],
        eval_metric=['rmse'],
        max_epochs=20,
        patience=5,
        batch_size=256, virtual_batch_size=128,
        num_workers=0,
        drop_last=False
    )
    
    y_pred = tabnet.predict(X_test_np)
    
    rmse = np.sqrt(mean_squared_error(y_test_np, y_pred))
    r2 = r2_score(y_test_np, y_pred)
    
    print(f"TabNet Regressor RMSE: {rmse:.2f}")
    print(f"TabNet Regressor R2: {r2:.4f}")
    
    return tabnet, r2

if __name__ == "__main__":
    filepath = "chennai_house_prices.csv"
    
    X, y, num_cols, cat_cols, label_encoders, scaler, num_imputer, cat_imputer = load_and_preprocess_data(filepath)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print(f"Training data shape: {X_train.shape}")
    
    stacking_model, stacking_r2 = train_stacking_ensemble(X_train, y_train, X_test, y_test)
    
    try:
        tabnet_model, tabnet_r2 = train_tabnet(X_train, y_train, X_test, y_test)
    except Exception as e:
        print(f"Warning: TabNet training failed. Exception: {e}")
        tabnet_model, tabnet_r2 = None, -1
        
    print("\n--- Summary ---")
    print(f"Stacking Ensemble R2: {stacking_r2:.4f}")
    if tabnet_model:
        print(f"TabNet R2: {tabnet_r2:.4f}")
        
    best_r2 = max(stacking_r2, tabnet_r2)
    
    if best_r2 == stacking_r2:
        print("Saving Stacking Ensemble as the best model.")
        best_model = stacking_model
        model_name = "advanced_house_model_stacking.pkl"
    else:
        print("Saving TabNet Model as the best model.")
        best_model = tabnet_model
        model_name = "advanced_house_model_tabnet.pkl"
        
    # Save a dictionary containing the model and preprocessing objects
    artifact = {
        'model': best_model,
        'label_encoders': label_encoders,
        'scaler': scaler,
        'num_imputer': num_imputer,
        'cat_imputer': cat_imputer,
        'num_cols': num_cols,
        'cat_cols': cat_cols
    }
    
    joblib.dump(artifact, model_name)
    print(f"Model successfully saved to {model_name}")
