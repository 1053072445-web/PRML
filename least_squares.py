import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

try:
    train_df = pd.read_excel('data.xlsx', sheet_name=0) # 第一个表单 Training Data
    test_df = pd.read_excel('data.xlsx', sheet_name=1)  # 第二个表单 Test Data

    # 提取训练集
    X_train = train_df[['x']].values
    y_train = train_df['y_complex'].values

    # 提取测试集
    X_test = test_df[['x_new']].values
    y_test = test_df['y_new_complex'].values

    # 2. 使用最小二乘法进行线性拟合
    model = LinearRegression()
    model.fit(X_train, y_train)

    # 3. 预测并计算误差
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    train_mse = mean_squared_error(y_train, y_train_pred)
    test_mse = mean_squared_error(y_test, y_test_pred)

    print(f"拟合公式: y = {model.coef_[0]:.4f}x + {model.intercept_:.4f}")
    print(f"训练集均方误差 (MSE): {train_mse:.4f}")
    print(f"测试集均方误差 (MSE): {test_mse:.4f}")

    # 4. 可视化
    plt.figure(figsize=(10, 6))
    plt.scatter(X_train, y_train, color='blue', alpha=0.5, label='Training Data')
    plt.scatter(X_test, y_test, color='red', marker='x', alpha=0.5, label='Test Data')
    plt.plot(X_train, y_train_pred, color='black', linewidth=2, label='Fitted Line')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.title('Linear Regression: Training vs Test Data')
    plt.legend()
    plt.show()

except FileNotFoundError:
    print("未找到 data.xlsx 文件，请确保文件位于代码同一目录下。")