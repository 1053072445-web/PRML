import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error

# 1. 加载数据
try:
    train_df = pd.read_excel('data.xlsx', sheet_name=0)
    test_df = pd.read_excel('data.xlsx', sheet_name=1)

    # 准备训练数据 (增加一列 1 作为偏置项 b)
    X_train = train_df[['x']].values
    X_train_bias = np.c_[np.ones((X_train.shape[0], 1)), X_train]
    y_train = train_df['y_complex'].values.reshape(-1, 1)

    # 准备测试数据
    X_test = test_df[['x_new']].values
    X_test_bias = np.c_[np.ones((X_test.shape[0], 1)), X_test]
    y_test = test_df['y_new_complex'].values.reshape(-1, 1)

    # 2. 牛顿法核心计算
    # 损失函数 J(theta) = (1/2m) * ||X*theta - y||^2
    # 梯度 Gradient = (1/m) * X.T * (X*theta - y)
    # 海森矩阵 Hessian = (1/m) * X.T * X
    
    m = len(y_train)
    theta = np.zeros((2, 1))  # 初始化 [b, w]

    # 计算一阶导 (Gradient)
    grad = (1/m) * X_train_bias.T @ (X_train_bias @ theta - y_train)
    
    # 计算二阶导 (Hessian)
    hessian = (1/m) * X_train_bias.T @ X_train_bias
    
    # 更新参数: theta = theta - inv(H) * grad
    # 对于线性回归，这一步其实等同于求解正规方程 (Normal Equation)
    theta = theta - np.linalg.inv(hessian) @ grad

    # 3. 提取结果
    b, w = theta[0][0], theta[1][0]
    
    # 4. 预测与评估
    y_train_pred = X_train_bias @ theta
    y_test_pred = X_test_bias @ theta

    train_mse = mean_squared_error(y_train, y_train_pred)
    test_mse = mean_squared_error(y_test, y_test_pred)

    print(f"牛顿法迭代完成（1步收敛）")
    print(f"拟合结果: y = {w:.4f}x + {b:.4f}")
    print(f"训练集 MSE: {train_mse:.4f}")
    print(f"测试集 MSE: {test_mse:.4f}")

    # 5. 可视化
    plt.figure(figsize=(10, 6))
    plt.scatter(X_train, y_train, color='blue', label='Train Data', alpha=0.4)
    plt.scatter(X_test, y_test, color='red', marker='x', label='Test Data', alpha=0.4)
    
    x_range = np.array([X_train.min(), X_train.max()])
    y_range = w * x_range + b
    plt.plot(x_range, y_range, color='green', linewidth=3, label='Newton Fit Line')
    
    plt.title("Newton's Method Linear Regression")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()

except Exception as e:
    print(f"发生错误: {e}")