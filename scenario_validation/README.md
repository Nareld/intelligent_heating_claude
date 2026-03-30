# 典型场景验证演示项目

## 项目简介

本项目针对智慧供热方案中的四个典型优化场景进行验证演示，并展示模型预测控制（MPC）技术的应用。

## 四个典型场景

1. **场景1：极寒天气应对** - 突发极寒天气，热负荷激增
2. **场景2：夜间低谷调节** - 夜间热负荷下降，利用低谷电价
3. **场景3：用户侧不平衡** - 部分用户过热，部分用户过冷
4. **场景4：设备故障应急** - 锅炉或循环泵故障

## 项目结构

```
scenario_validation/
├── scenarios/          # 四个场景的验证代码
│   ├── scenario1_extreme_cold.py
│   ├── scenario2_night_valley.py
│   ├── scenario3_user_imbalance.py
│   └── scenario4_equipment_fault.py
├── mpc/               # MPC控制器实现
│   ├── mpc_controller.py
│   └── system_model.py
├── utils/             # 工具函数
│   ├── visualization.py
│   └── metrics.py
├── results/           # 验证结果
├── main.py           # 主程序
├── requirements.txt  # 依赖包
└── README.md         # 本文件
```

## MPC技术应用

模型预测控制（MPC）在每个场景中的应用：
- **预测模型**：基于系统动态模型预测未来状态
- **滚动优化**：在预测时域内求解最优控制序列
- **反馈校正**：根据实际测量值修正预测偏差
- **约束处理**：满足设备、管网、用户侧的各种约束

## 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 运行所有场景验证
python main.py

# 运行单个场景
python scenarios/scenario1_extreme_cold.py
```

## 验证内容

每个场景的验证包括：
1. 场景描述与问题定义
2. MPC控制器设计
3. 仿真运行
4. 效果对比（MPC vs 传统方法）
5. 可视化结果
6. 性能指标分析
