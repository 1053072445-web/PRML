import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 1. 加载数据
try:
    train_df = pd.read_excel('data.xlsx', sheet_name=0)
    test_df = pd.read_excel('data.xlsx', sheet_name=1)

    X_train_raw = train_df[['x']].values
    y_train = train_df['y_complex'].values.reshape(-1, 1)
    X_test_raw = test_df[['x_new']].values
    y_test = test_df['y_new_complex'].values.reshape(-1, 1)

    # 2. 精确特征工程：傅里叶级数特征
    # 策略：只对原始 x 进行标准化以拟合线性趋势，保留未经缩放的 sin/cos 以拟合波幅
    x_mean = X_train_raw.mean()
    x_std = X_train_raw.std()

    X_train_scaled_linear = (X_train_raw - x_mean) / x_std
    X_test_scaled_linear = (X_test_raw - x_mean) / x_std

    def build_fourier_features(X_raw, X_scaled_linear, max_freq=6):
        n_samples = len(X_raw)
        # 第一列：常数项 (Bias) b
        # 第二列：标准化后的 x (用于捕捉整体向下的直线趋势)
        features = np.c_[np.ones((n_samples, 1)), X_scaled_linear]

        # 增加连续频率的傅里叶项 (用原始 x 计算，保证物理频率真实)
        for freq in range(1, max_freq + 1):
            features = np.c_[features,
                             np.sin(freq * X_raw),
                             np.cos(freq * X_raw)]
        return features

    # 最高频率设为 6，足以覆盖数据中肉眼可见的波动
    X_train_feat = build_fourier_features(X_train_raw,
                                          X_train_scaled_linear,
                                          max_freq=6)
    X_test_feat = build_fourier_features(X_test_raw,
                                         X_test_scaled_linear,
                                         max_freq=6)

    # 3. 梯度下降参数设置
    learning_rate = 0.1  # 去除了缩放干扰，可以大胆使用 0.1 的学习率
    epochs = 15000  # 给予足够的迭代次数让振幅生长
    m = len(y_train)
    n_features = X_train_feat.shape[1]

    theta = np.zeros((n_features, 1))
    loss_history = []

    # 4. 执行梯度下降
    for i in range(epochs):
        y_pred = X_train_feat @ theta
        error = y_pred - y_train
        gradient = (1 / m) * X_train_feat.T @ error
        theta -= learning_rate * gradient

        loss = np.mean(error**2)
        loss_history.append(loss)

        if (i + 1) % 3000 == 0:
            print(f"Epoch {i+1}, MSE Loss: {loss:.4f}")

    # 5. 测试集评估
    y_test_pred = X_test_feat @ theta
    test_mse = np.mean((y_test_pred - y_test)**2)

    print("-" * 30)
    print("傅里叶特征梯度下降拟合完成！")
    print(f"最终训练集 MSE: {loss_history[-1]:.4f}")
    print(f"最终测试集 MSE: {test_mse:.4f}")

    # 6. 可视化
    plt.figure(figsize=(14, 6))

    # 绘制高精度拟合曲线 (生成 500 个点让曲线丝滑)
    X_plot_raw = np.linspace(X_train_raw.min(), X_train_raw.max(),
                             500).reshape(-1, 1)
    X_plot_scaled_linear = (X_plot_raw - x_mean) / x_std
    X_plot_feat = build_fourier_features(X_plot_raw,
                                         X_plot_scaled_linear,
                                         max_freq=6)
    y_plot_pred = X_plot_feat @ theta

    # 画图
    plt.subplot(1, 2, 1)
    plt.scatter(X_train_raw,
                y_train,
                color='blue',
                s=20,
                alpha=0.5,
                label='Actual Data')
    plt.plot(X_plot_raw,
             y_plot_pred,
             color='red',
             linewidth=2.5,
             label='Fourier GD Fit')
    plt.title('Perfect Fit with Fourier Series & Gradient Descent')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.legend()
    plt.grid(True, alpha=0.3)

    # 损失下降曲线
    plt.subplot(1, 2, 2)
    plt.plot(range(len(loss_history)), loss_history, color='green')
    plt.title('Loss Curve (MSE)')
    plt.xlabel('Epochs')
    plt.ylabel('MSE')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    # (可选) 打印出权重，看看哪个频率真正发挥了作用
    print("\n特征权重分析:")
    print(f"直线截距(Bias): {theta[0][0]:.4f}, 直线斜率(x): {theta[1][0]:.4f}")

except Exception as e:
    print(f"运行出错: {e}")
