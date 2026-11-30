# Orchid

```
rl-action-confidence/
├── configs/
│   ├── garnet_grid.yaml          # Сетки: gamma, шум (gauss/outliers), бюджет эпизодов
│   ├── riverswim.yaml
│   └── cliff_trap.yaml
├── src/
│   ├── envs/
│   │   ├── __init__.py
│   │   ├── tabular_mdps.py       # Garnet, RiverSwim, Cliff-Trap (возвращают P, R, terminal_mask)
│   │   └── reward_noise.py       # Обертки шума: Gaussian, Student-t, редкие выбросы
│   ├── oracle.py                 # Value Iteration, visitation weights, Action-ECE, OER, Regret, AURC
│   ├── agents/
│   │   ├── base.py               # Единый интерфейс: predict_q_samples(states) -> [M, B, A]
│   │   ├── bootstrapped_dqn.py   # Bootstrapped DQN + Randomized Prior Functions
│   │   ├── mc_dropout_dqn.py     # MC Dropout DQN
│   │   ├── ensemble_qrdqn.py     # Ensemble QR-DQN (разделение алеаторной и эпистемической дисперсии)
│   │   └── bayes_tabular.py      # Табличный байесовский ориентир (Posterior Sampling)
│   ├── calibration.py            # Пост-калибровка (температура, gap-normalized conformal)
│   └── train_loop.py             # 3 режима: passive (eps-greedy), active (UCB/TS), TD-weighted
├── scripts/
│   ├── sanity_check_oracle.py    # Быстрая проверка оракула и метрик без обучения нейросетей
│   ├── run_sweep.py              # Запуск матрицы экспериментов по сидам (сохранение в Parquet/CSV)
│   └── plot_figures.py           # Reliability diagrams, Risk-Coverage, OER@0.9 vs gamma
├── results/                      # Логи и артефакты (в .gitignore)
├── pyproject.toml
└── README.md
```
