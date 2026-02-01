# MARL-E: CLV-aware Pricing in Multi-Agent Reinforcement Learning

This project investigates the impact of Customer Lifetime Value (CLV)-based pricing on algorithmic collusion and price discrimination in a multi-seller marketplace simulation, using real-world data from the Olist E-commerce dataset.

## Project Overview

We simulate a competitive market where multiple sellers (agents) interact using Reinforcement Learning (MARL). We compare different pricing strategies and regulatory mechanisms:

*   **Baseline (G1)**: Standard profit maximization with single class-level pricing.
*   **CLV-Based (G2)**: Profit maximization with customer segmentation (High/Mid/Low CLV) pricing.
*   **Regulated (G3)**: CLV-based pricing with explicit penalty terms for price discrimination.

**Key Research Questions:**
1.  Does CLV-based segmented pricing alleviate algorithmic collusion compared to single pricing?
2.  Does it inadvertently increase price discrimination against high-value customers?
3.  Can a "discrimination penalty" mechanism effectively balance fairness and profit?

## Directory Structure

```
├── data_raw/          # Original Olist dataset (CSV files)
├── data_processed/    # Cleaned data, feature tables, and CLV labels
├── models/            # Trained ML models (CLV prediction, Demand estimation)
├── env/               # Gym-style simulation environment (MultiSellerEnv)
├── rl/                # MARL algorithms (MADDPG/MAPPO) and training scripts
├── experiments/       # Configuration and results for G1, G2, G4 experiments
├── notebooks/         # Jupyter notebooks for EDA, visualization, and analysis
├── reports/           # Intermediate reports and final paper drafts
├── RP.md              # Detailed Research Proposal
├── RP-PLAN.md         # Step-by-step Execution Plan
└── README.md          # Project documentation (this file)
```

## Getting Started

### Prerequisites

*   Python 3.8+
*   Pandas, NumPy, Scikit-learn, LightGBM/XGBoost
*   PyTorch
*   Gymnasium (or OpenAI Gym)

### Execution Roadmap

1.  **Phase 0**: Initialization
2.  **Phase 1**: Data Cleaning & CLV Modeling
3.  **Phase 2**: Demand Modeling (Segment-based)
4.  **Phase 3**: Environment Construction
5.  **Phase 4**: RL Training (G1, G2, G3)
6.  **Phase 5**: Analysis & Metrics
7.  **Phase 6**: Reporting
