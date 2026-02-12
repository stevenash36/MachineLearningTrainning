import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, roc_auc_score, accuracy_score
import xgboost as xgb

# 載入 GitHub 資料
url = "https://raw.githubusercontent.com/kevinrioharris/Telco-Customer-Churn-Analysis/main/data_telco_customer_churn.csv"
df = pd.read_csv(url)

print("欄位:", df.columns)
print(df.head())

# 將 target 轉換成 0/1
df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})

# 分離特徵與標籤
X = df.drop('Churn', axis=1)
y = df['Churn']

# 類別型與數值型欄位
categorical_cols = X.select_dtypes(include=['object']).columns
numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns

# One-hot encoding
X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

# 確保所有欄位都是數值型 (float) 
X = X.astype(float)

# 數值標準化
scaler = StandardScaler()
X[numeric_cols] = scaler.fit_transform(X[numeric_cols])

# 分割資料
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 建立 XGBoost 模型
model = xgb.XGBClassifier(
    n_estimators=200,       # 樹的數量
    max_depth=6,            # 樹的深度
    learning_rate=0.05,     # 學習率
    subsample=0.8,          # 每棵樹的樣本比例
    colsample_bytree=0.8,   # 每棵樹的特徵比例
    eval_metric="logloss",  # 評估指標
    use_label_encoder=False,
    random_state=42
)

# 訓練
model.fit(X_train, y_train)

# 預測
y_pred = model.predict(X_test)
y_pred_prob = model.predict_proba(X_test)[:, 1]

# 評估
accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_pred_prob)

print(f"Test Accuracy: {accuracy:.4f}")
print("F1-score:", f1)
print("ROC-AUC:", roc_auc)
