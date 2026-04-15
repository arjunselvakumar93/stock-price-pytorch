import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import yfinance as yf

import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import root_mean_squared_error

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

ticker = 'AAPL'
df = yf.download(ticker, start='2010-01-01', end='2024-06-30')

# Plot close price
df['Close'].plot(figsize=(12, 6))
plt.title(f'{ticker} Close Price')
plt.show()

# Scale the Close column
scaler = StandardScaler()
df['Close'] = scaler.fit_transform(df[['Close']])

sequence_length = 30

X = []
y = []

close_data = df['Close'].values

for i in range(len(close_data) - sequence_length):
    X.append(close_data[i:i + sequence_length])
    y.append(close_data[i + sequence_length])

X = np.array(X)
y = np.array(y)

# Reshape X for LSTM: (samples, sequence_length, input_dim)
X = X.reshape(X.shape[0], X.shape[1], 1)
y = y.reshape(y.shape[0], 1)

train_size = int(len(X) * 0.8)

X_train = torch.from_numpy(X[:train_size]).float().to(device)
y_train = torch.from_numpy(y[:train_size]).float().to(device)

X_test = torch.from_numpy(X[train_size:]).float().to(device)
y_test = torch.from_numpy(y[train_size:]).float().to(device)


class PredictionModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim):
        super(PredictionModel, self).__init__()

        self.num_layers = num_layers
        self.hidden_dim = hidden_dim

        self.lstm = nn.LSTM(
            input_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            dropout=0.2
        )
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(device)

        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out


model = PredictionModel(input_dim=1, hidden_dim=32, num_layers=2, output_dim=1).to(device)

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

num_epochs = 200

for epoch in range(num_epochs):
    model.train()

    y_train_pred = model(X_train)
    loss = criterion(y_train_pred, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 25 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.6f}")

model.eval()
with torch.no_grad():
    y_train_pred = model(X_train)
    y_test_pred = model(X_test)

# Move to CPU and convert to numpy
y_train_np = y_train.cpu().numpy()
y_test_np = y_test.cpu().numpy()
y_train_pred_np = y_train_pred.cpu().numpy()
y_test_pred_np = y_test_pred.cpu().numpy()

# Inverse transform back to original stock price scale
y_train_np = scaler.inverse_transform(y_train_np)
y_test_np = scaler.inverse_transform(y_test_np)
y_train_pred_np = scaler.inverse_transform(y_train_pred_np)
y_test_pred_np = scaler.inverse_transform(y_test_pred_np)

train_rmse = root_mean_squared_error(y_train_np[:, 0], y_train_pred_np[:, 0])
test_rmse = root_mean_squared_error(y_test_np[:, 0], y_test_pred_np[:, 0])

print(f"Train RMSE: {train_rmse:.4f}")
print(f"Test RMSE: {test_rmse:.4f}")

fig = plt.figure(figsize=(12, 6))
gs = fig.add_gridspec(4, 1)

ax1 = fig.add_subplot(gs[:3, 0])
test_dates = df.iloc[sequence_length + train_size:].index

ax1.plot(test_dates, y_test_np[:, 0], label='Actual')
ax1.plot(test_dates, y_test_pred_np[:, 0], label='Predicted')
ax1.legend()
ax1.set_title(f'{ticker} Close Price Prediction (Test Set) - RMSE: {test_rmse:.4f}')
ax1.set_xlabel('Date')
ax1.set_ylabel('Close Price')

ax2 = fig.add_subplot(gs[3, 0])
errors = np.abs(y_test_np[:, 0] - y_test_pred_np[:, 0])
ax2.axhline(test_rmse, color='red', linestyle='--', label='Test RMSE')
ax2.plot(test_dates, errors, label='Prediction Error')
ax2.legend()
ax2.set_title('Prediction Error')
ax2.set_xlabel('Date')
ax2.set_ylabel('Error')

plt.tight_layout()
plt.show()