# Agent Reinforcement Trainer (ART) - Sample Implementation

## 🎯 Mục tiêu dự án
Tạo ra một ví dụ hoàn chỉnh về Agent Reinforcement Trainer sử dụng GRPO (Generalized Reward Policy Optimization) dựa trên framework OpenPipe/ART.

## 🏗️ Kiến trúc tổng quan

### 1. Core Components
- **ART Client**: Interface với ứng dụng của bạn
- **ART Server**: Xử lý inference và training với GPU
- **Trajectory System**: Lưu trữ conversation history và rewards
- **GRPO Trainer**: Thuật toán reinforcement learning

### 2. Training Loop
1. **Inference Phase**: Agent thực hiện tasks và tạo trajectories
2. **Reward Assignment**: Đánh giá performance và gán rewards
3. **Training Phase**: Cập nhật model weights sử dụng GRPO
4. **Checkpoint**: Lưu và load improved model

## 📂 Cấu trúc dự án
```
Sample-ART/
├── examples/
│   ├── basic_agent/          # Ví dụ cơ bản
│   ├── email_agent/          # Email search agent
│   ├── game_agent/           # Game playing agent (2048, Tic-Tac-Toe)
│   └── tool_usage_agent/     # MCP server integration
├── core/
│   ├── art_framework/        # Core ART implementation
│   ├── environments/         # Task environments
│   ├── rewards/              # Reward functions
│   └── models/               # Model configurations
├── analysis/
│   └── performance_study/    # Phân tích hiệu suất
└── docs/
    └── technical_analysis/   # Phân tích kỹ thuật chi tiết
```

## 🚀 Bắt đầu
1. Cài đặt dependencies: `pip install -r requirements.txt`
2. Chạy basic example: `python examples/basic_agent/main.py`
3. Xem analysis: `jupyter notebook analysis/performance_study.ipynb`