# Caro AI 11×11 — Multi-Level Game AI & Benchmark Suite

[![CI](https://github.com/SGU-2627-PBL-AdvancedAI/caro_ai_11x11/actions/workflows/ci.yml/badge.svg)](https://github.com/SGU-2627-PBL-AdvancedAI/caro_ai_11x11/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.39%2B-FF4B4B?logo=streamlit&logoColor=white)

Hệ thống AI đa cấp độ cho trò chơi **Caro / Free Gomoku 11×11**, bao gồm game engine chuẩn hóa, **7 tác tử AI** (từ *Random* đến *AlphaGo-inspired Hybrid PUCT-MCTS*), khung giải đấu đa tiến trình (4.520 ván kèm thống kê Elo/CI95 và 03 nghiên cứu Ablation), 08 Notebook tái lập thực nghiệm và ứng dụng Web **Streamlit** hỗ trợ giải thích nước đi (XAI).

---

## 1. Cấu trúc thư mục

```text
caro_ai_11x11/
├── .github/workflows/ci.yml                        # GitHub Actions kiểm tra cú pháp (flake8) và chạy pytest
├── .streamlit/config.toml                          # Cấu hình giao diện và server Streamlit
├── checkpoints/
│   ├── 05_cnn_policy_best.pt                       # Trọng số mạng Policy ResNet-4×64 Cấp 5 (1.17 MB)
│   └── 06_rl_best.pt                               # Trọng số mạng Masked Dueling DQN Cấp 6 (0.62 MB)
├── configs/
│   ├── default.yaml                                # Cấu hình luật chơi và tham số thực nghiệm chung
│   └── rl_config.yaml                              # Cấu hình huấn luyện học tăng cường
├── data/
│   └── 05_cnn_resnet_dataset_11x11.npz             # Dữ liệu huấn luyện/kiểm định Cấp 5 (chia theo ván + khử trùng D4)
├── docs/
│   ├── CaroAI_11x11_Baocao.pdf                     # Báo cáo kỹ thuật hoàn chỉnh (PDF)
│   ├── CaroAI_11x11_slide.pdf                      # Slide trình bày tổng quan (PDF)
│   └── poster.png                                  # Poster nghiên cứu
├── notebooks/
│   ├── 01_level1_random_baseline.ipynb             # Thực nghiệm Cấp 1 (Random Baseline)
│   ├── 02_level2_rule_based_heuristic.ipynb        # Thực nghiệm Cấp 2 (Rule-Based Heuristic)
│   ├── 03_level3_minimax_alphabeta.ipynb           # Thực nghiệm Cấp 3 (Minimax Alpha-Beta + TT)
│   ├── 04_level4_mcts_uct.ipynb                    # Thực nghiệm Cấp 4 (MCTS-UCT)
│   ├── 05_level5_cnn_policy_resnet.ipynb           # Thực nghiệm Cấp 5 (CNN Policy ResNet)
│   ├── 06_level6_rl_dueling_dqn.ipynb              # Thực nghiệm Cấp 6 (Dueling Double-DQN)
│   ├── 07_level7_alphago_puct.ipynb                # Thực nghiệm Cấp 7 (AlphaGo-inspired PUCT)
│   └── 08_tournament_benchmark.ipynb               # Giải đấu Round-Robin, 03 Ablation & xuất bảng/biểu đồ
├── results/
│   ├── figures/                                    # 20 biểu đồ phân tích thực nghiệm (.png)
│   ├── logs/                                       # Nhật ký ván đấu thô (.jsonl): cấp 1–7, tournament/ và ui_matches/
│   ├── tables/                                     # Các bảng số liệu thống kê (.csv) và metadata (.json)
│   └── video/
│       └── demo.mp4                                # Video demo ứng dụng Web Streamlit
├── src/
│   ├── caro_env.py                                 # Game Engine Caro 11×11 (8 API chuẩn)
│   ├── heuristic.py                                # Hàm lượng giá trạng thái, đòn kép và lọc nước đi ứng viên
│   ├── agents/                                     # BaseAgent và 7 tác tử từ Cấp 1 đến Cấp 7
│   ├── train_cnn.py                                # Kịch bản huấn luyện và đánh giá Cấp 5
│   ├── train_rl.py                                 # Kịch bản huấn luyện Cấp 6 (DQfD + Curriculum Double-DQN)
│   ├── tournament.py                               # Bộ điều phối giải đấu đa tiến trình, tính CI95, Elo & Ablation
│   └── ui_app.py                                   # Ứng dụng giao diện Web Streamlit
├── tests/                                          # 07 module kiểm thử đơn vị tự động (103 unit tests pytest)
├── main.py                                         # Điểm khởi chạy nhanh ứng dụng Streamlit
├── requirements.txt
├── pytest.ini
└── README.md
```

---

## 2. Cài đặt & Khởi chạy nhanh

### Cài đặt môi trường (Python 3.11+)

```bash
conda create -n caro-ai python=3.11 -y
conda activate caro-ai

python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Chạy kiểm thử đơn vị (103 unit tests)

```bash
pytest -v
```

### Chạy ứng dụng Web Streamlit

```bash
python main.py
# Hoặc:
streamlit run src/ui_app.py
```

Ứng dụng cung cấp 3 chế độ (video minh họa đặt tại [`results/video/demo.mp4`](results/video/demo.mp4)):
- **Người vs Máy:** Chọn cấp độ AI (`1 -> 7`), chọn quân `X` hoặc `O`, đi lại (`Undo`), xin gợi ý từ Cấp 7, xem bảng giải thích Top nước đi ứng viên (XAI) và lưu lịch sử ván đấu.
- **Máy vs Máy:** Cho 2 cấp AI bất kỳ thi đấu nhiều trận liên tiếp (hoán đổi lượt X/O 50/50), lưu log `.jsonl` và xuất biểu đồ PNG/CSV.
- **Lịch sử & Replay:** Nạp lại bất kỳ tệp `.jsonl` nào trong `results/logs/` để xem lại diễn biến từng nước đi.

---

## 3. Đặc tả môi trường & Kết quả Benchmark

### Đặc tả trò chơi (`GAME_SPEC`)
- **Bàn cờ:** $11 \times 11$ ($121$ ô, ánh xạ hành động phẳng $a = r \cdot 11 + c \in \{0, \dots, 120\}$); đối kháng 2 người, tổng bằng không, quan sát đầy đủ, tất định. Quân `X (+1)` đi trước, quân `O (-1)` đi sau.
- **Luật thắng & hòa (Free Gomoku):** Tạo chuỗi $\ge 5$ quân liên tiếp theo 4 hướng (ngang, dọc, 2 đường chéo) để thắng ngay (không cấm quá 5, không chặn 2 đầu); hòa khi kín 121 ô.
- **API ([`src/caro_env.py`](src/caro_env.py)):** `reset()`, `legal_actions()`, `step(action)`, `is_terminal()`, `result(perspective)`, `render()`, `clone()`, `undo()`.

### Kết quả Giải đấu Round-Robin 7 cấp độ

Giải đấu trong [`src/tournament.py`](src/tournament.py) và [`notebooks/08_tournament_benchmark.ipynb`](notebooks/08_tournament_benchmark.ipynb) thi đấu **100 ván/cặp × 21 cặp = 2.100 ván mỗi chế độ** (tổng **4.200 ván Round-Robin + 320 ván Ablation = 4.520 ván**), cân bằng **50/50 lượt X–O** trên 20 khai cuộc đối xứng và 5 seed `(42, 102, 202, 302, 402)`.

| Cấp | Agent ID | Phương pháp cài đặt | Score% (`200ms`) | Elo (TB) | `avg / p95` ms (TB) | Score% (`default`) | Elo (Def) | Train Time | Checkpoint |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | `L1_Random` | Chọn ngẫu nhiên đều trên các nước hợp lệ | `0.00%` | 505.4 | `0.03 / 0.04` | `0.00%` | 520.6 | `0 s` | `0 MB` |
| **2** | `L2_RuleBased` | 7 tầng luật chiến thuật + đòn kép + Look-Ahead 3-ply | `73.00%` | 1801.7 | `33.6 / 94.9` | `70.25%` | 1772.2 | `0 s` | `0 MB` |
| **3** | `L3_Minimax` | Minimax + Alpha-Beta + Zobrist TT + Killer + Iterative Deepening | **`73.33%`** | **1804.6** | `154.8 / 207.5` | **`70.58%`** | **1774.9** | `0 s` | `0 MB` |
| **4** | `L4_MCTS` | MCTS-UCT chuẩn $[0,1]$ + Progressive Widening + Heavy Playout | `64.00%` | 1727.9 | `167.8 / 203.0` | `64.67%` | 1727.4 | `0 s` | `0 MB` |
| **5** | `L5_CNN` | PyTorch `ResNet-4×64` (4 kênh canonical, chia tập theo ván + khử trùng $D_4$) | `53.33%` | 1640.6 | `5.4 / 10.7` | `53.25%` | 1635.7 | `185.0 s` | `1.17 MB` |
| **6** | `L6_RL` | Masked Dueling Double-DQN (`ResGN-3×48`) + Potential Shaping + DQfD + Self-Play | `22.58%` | 1293.9 | `3.3 / 5.6` | `23.67%` | 1318.5 | `449.3 s` | `0.62 MB` |
| **7** | `L7_AlphaGo` | AlphaGo-inspired: Ensemble Prior (`L5+L6`) + Blended Value + PUCT + Zobrist Cache | `63.75%` | 1725.9 | `171.6 / 212.5` | `67.58%` | 1750.7 | `634.3 s`* | `1.79 MB`* |

*\*Cấp 7 kết hợp trực tiếp 2 trọng số từ Cấp 5 (`1.17 MB`) và Cấp 6 (`0.62 MB`). Ở chế độ `default_config`, `L7_AlphaGo` thắng đối đầu trực tiếp cả `L3_Minimax` (`59% - 41%`) lẫn `L4_MCTS` (`57% - 43%`). Đây là kiến trúc AlphaGo-inspired thu gọn cho bàn 11×11 trên CPU, không phải bản tái tạo đầy đủ hệ thống AlphaGo nguyên bản.*

---

## 4. Huấn luyện & Tái lập thực nghiệm

### Huấn luyện mạng Policy Network (Cấp 5)

```bash
python -u src/train_cnn.py \
  --train-games 140 --val-games 20 --test-games 20 \
  --teacher mixed --res-channels 64 --num-res-blocks 4 \
  --epochs 15 --batch-size 128 --lr 1.5e-3 --weight-decay 1e-4 \
  --seed 42 \
  --dataset-path data/05_cnn_resnet_dataset_11x11.npz \
  --save-path checkpoints/05_cnn_policy_best.pt
```

### Huấn luyện tác tử Học tăng cường (Cấp 6)

```bash
python -u src/train_rl.py \
  --dqfd-demo-games 100 --dqfd-pretrain-steps 1000 \
  --dqfd-margin 0.15 --dqfd-margin-weight 0.15 --dqfd-online-ratio 0.25 \
  --stage1-episodes 100 --stage2-episodes 450 --stage3-episodes 450 \
  --eval-every 150 --eval-games 16 \
  --res-channels 48 --num-res-blocks 3 --batch-size 64 --train-freq 8 \
  --lr 5e-4 --shaping-mode potential --potential-weight 0.15 \
  --seed 42 \
  --save-path checkpoints/06_rl_best.pt \
  --log-path results/tables/06_rl_dqn6a_training_log.csv
```

### Tái lập Giải đấu Round-Robin & 03 Ablation

- **Qua Notebook:** Mở [`notebooks/08_tournament_benchmark.ipynb`](notebooks/08_tournament_benchmark.ipynb), chọn `RUN_MODE = "official_100"` (hoặc `"quick"`) và chạy tuần tự các ô để tái tạo bảng CSV và biểu đồ trong `results/`.
- **Qua CLI:**
  ```bash
  python -m src.tournament --mode both --games 100 --time-budget 0.20 --ablations --ablation-games 20
  ```

---

## 5. Tài liệu, Tham khảo & Nhóm thực hiện

- **Tài liệu kỹ thuật:** [Báo cáo PDF](docs/CaroAI_11x11_Baocao.pdf) · [Slide thuyết trình](docs/CaroAI_11x11_slide.pdf) · [Poster](docs/poster.png) · [Video Demo](results/video/demo.mp4)
- **Thư viện chính:** `NumPy`, `PyTorch`, `Pandas`, `Matplotlib`, `Streamlit`, `PyYAML`, `tqdm`, `imageio-ffmpeg`, `pytest`.
- **Tài liệu tham khảo:**
  1. Mark Liu, *AlphaGo Simplified: Rule-Based AI and Deep Learning in Everyday Games*, CRC Press (2024).
  2. Stuart Russell & Peter Norvig, *Artificial Intelligence: A Modern Approach* (4th ed., 2021).
  3. Richard S. Sutton & Andrew G. Barto, *Reinforcement Learning: An Introduction* (2nd ed., 2018).
  4. Silver et al. (2016), *Mastering the game of Go with deep neural networks and tree search*, Nature; Wang et al. (ICML 2016); van Hasselt et al. (AAAI 2016); Ng, Harada & Russell (ICML 1999); Hester et al. (AAAI 2018).
- **Nhóm thực hiện:** Hồ Hoàng Khang, Trương Quốc Lê Huy, Tô Gia Huy — Hướng dẫn: TS. Đỗ Như Tài (Khoa Công nghệ Thông tin, Trường Đại học Sài Gòn).
