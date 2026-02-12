import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score, roc_auc_score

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

# 轉成 numpy array
X = X.values
y = y.values

# 分割資料
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 轉換成 tensor
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1)
y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1)

train_dataset = TensorDataset(X_train, y_train)
test_dataset = TensorDataset(X_test, y_test)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64)

# 定義 MLP 模型
class MLP(nn.Module):
    def __init__(self, input_dim):
        super(MLP, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        return self.net(x)

model = MLP(input_dim=X_train.shape[1])

# 損失函數與優化器
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 訓練迴圈
for epoch in range(20):
    model.train()
    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
    print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

# 測試
model.eval()
with torch.no_grad():
    y_pred = model(X_test)
    y_pred_class = (y_pred > 0.5).float()
    accuracy = (y_pred_class.eq(y_test).sum() / y_test.shape[0]).item()
    print(f"Test Accuracy: {accuracy:.4f}")

    # 額外評估指標
    y_true = y_test.numpy()
    y_pred_class_np = y_pred_class.numpy()
    y_pred_np = y_pred.numpy()

    print("F1-score:", f1_score(y_true, y_pred_class_np))
    print("ROC-AUC:", roc_auc_score(y_true, y_pred_np))
