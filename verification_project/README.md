# 智慧供热验证性项目

## 项目简介

本项目是对《背压式热电厂智慧供热改造项目方案》中核心算法的验证实现，包括：
1. 基于 LSTM 的热负荷预测模型
2. 多目标优化调度算法
3. 效果对比与可视化

## 项目结构

```
verification_project/
├── data/              # 数据生成与存储
├── models/            # LSTM 预测模型
├── optimization/      # 优化调度算法
├── utils/             # 工具函数
├── results/           # 结果输出
├── main.py           # 主程序
└── requirements.txt  # 依赖包
```

## 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 运行验证
python main.py
```

## 验证内容

1. **热负荷预测**：使用 LSTM 模型预测未来 24 小时热负荷
2. **优化调度**：基于预测结果进行多目标优化
3. **效果对比**：对比传统方法与智能优化方法的效果
