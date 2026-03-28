import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

# 1. 加载数据并修正列名
try:
    train_df = pd.read_excel('data.xlsx', sheet_name=0)
    test_df = pd.read_excel('data.xlsx', sheet_name=1)

    X_train = train_df[['x']].values
    y_train = train_df['y_complex'].values.reshape(-1, 1)

    # 使用你修正后的列名 y_new_complx
    X_test = test_df[['x_new']].values
    y_test = test_df['y_new_complex'].values.reshape(-1, 1)

    # 2. 特征缩放 (梯度下降的关键步骤)
    scaler_X = StandardScaler()
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)

    # 3. 梯度下降参数设置
    learning_rate = 0.01
    epochs = 1000
    m = len(y_train)
    
    # 初始化权重 w 和 偏置 b
    w = 0.0
    b = 0.0
    
    loss_history = []

    # 4. 开始迭代
    for i in range(epochs):
        # 预测值
        y_pred = w * X_train_scaled + b
        
        # 计算梯度
        dw = (1/m) * np.sum((y_pred - y_train) * X_train_scaled)
        db = (1/m) * np.sum(y_pred - y_train)
        
        # 更新参数
        w -= learning_rate * dw
        b -= learning_rate * db
        
        # 记录损失 (MSE)
        loss = np.mean((y_pred - y_train)**2)
        loss_history.append(loss)

    # 5. 在测试集上评估
    y_test_pred_scaled = w * X_test_scaled + b
    test_mse = np.mean((y_test_pred_scaled - y_test)**2)
    train_mse = loss_history[-1]

    print(f"迭代完成！")
    print(f"最终参数: w={w:.4f}, b={b:.4f}")
    print(f"训练集 MSE: {train_mse:.4f}")
    print(f"测试集 MSE: {test_mse:.4f}")

    # 6. 可视化损失下降过程
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(loss_history)
    plt.title("Loss Reduction (Training)")
    plt.xlabel("Epochs")
    plt.ylabel("MSE")

    plt.subplot(1, 2, 2)
    plt.scatter(X_test, y_test, color='red', label='Test Data', alpha=0.5)
    # 逆缩放回原始坐标系显示拟合线
    X_range = np.linspace(X_test.min(), X_test.max(), 100).reshape(-1, 1)
    X_range_scaled = scaler_X.transform(X_range)
    y_range_pred = w * X_range_scaled + b
    plt.plot(X_range, y_range_pred, color='black', label='GD Fitted Line')
    plt.legend()
    plt.title("GD Fit on Test Data")
    
    plt.show()

except Exception as e:
    print(f"运行出错: {e}")