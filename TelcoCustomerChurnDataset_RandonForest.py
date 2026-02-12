import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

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

# 確保所有欄位都是數值型
X = X.astype(float)

# 數值標準化
scaler = StandardScaler()
X[numeric_cols] = scaler.fit_transform(X[numeric_cols])

# 分割資料
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 建立隨機森林模型
rf_model = RandomForestClassifier(
    n_estimators=200,   # 樹的數量
    max_depth=None,     # 樹的最大深度（None = 不限制）
    random_state=42,
    n_jobs=-1           # 使用所有 CPU 核心加速
)

# 訓練
rf_model.fit(X_train, y_train)

# 預測
y_pred = rf_model.predict(X_test)
y_pred_prob = rf_model.predict_proba(X_test)[:,1]

# 評估
print("Accuracy:", accuracy_score(y_test, y_pred))
print("F1-score:", f1_score(y_test, y_pred))
print("ROC-AUC:", roc_auc_score(y_test, y_pred_prob))

# 額外：顯示特徵重要性
importances = rf_model.feature_importances_
indices = np.argsort(importances)[::-1]
print("\nTop 10 Features by Importance:")
for i in range(10):
    print(f"{X.columns[indices[i]]}: {importances[indices[i]]:.4f}")
