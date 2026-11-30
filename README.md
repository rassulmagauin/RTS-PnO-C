# Continuous RTS-PnO

Code for **Continuous RTS-PnO: Constraint-Aware Training for Robust Rolling-Horizon Budget Allocation**
R. Magauin, F. Lyu, L. Han, X. Liu. ICLR 2026 Workshop on AI for Mechanism Design (AIMS).

This repo is a fork of RTS-PnO by Fuyuan Lyu et al. RTS-PnO forecasts a price series and spends a fixed budget over the next `pred_len` steps. The forecaster is trained end to end with a decision loss (SPO+, through PyEPO and Gurobi). The original method plans once and then executes the whole plan.

## What I added

* **Rolling horizon (MPC) evaluation:** `core/src/allocate/experiment_mpc.py`, `core/src/run_mpc.py`. At each step the model predicts, executes only the first action, sees the real price, and plans again.
* **Safety cap:** `first_step_cap` in `core/src/models/Allocate.py` limits how much of the budget can go into one step, so the budget is spread out. The solver also falls back safely when a plan is infeasible on very volatile data.
* **Cap aware training:** `core/src/allocate/experiment_pno.py` builds the training solver with the same cap, so the decision loss sees the constraint that is used at execution time.
* **New FX pairs and configs:** `core/configs/PatchTST/<pair>/` (`pno.yaml`, `mpc.yaml`).
* **Sweeps and figures:** `core/run_*sensitivity*.sh`, `core/run_parallel_pno_training.sh`, `core/graph_*.py`.

Across 11 currency pairs this cuts decision regret by up to 48%.

## How to run

From `core/`:

```
python src/run_pno.py --config configs/PatchTST/usdsgd/pno.yaml   # decision focused training, saves model.pt and constraint.pt
python src/run_mpc.py --config configs/PatchTST/usdsgd/mpc.yaml   # rolling horizon evaluation with the cap
```

`mpc.yaml` reads the trained model from `prev_exp_id` and sets the cap with `mpc_first_step_cap`.

---

*The original RTS-PnO README follows.*

# RTS-PnO
Risk-aware Fund Allocation based on Time-Series Forcasting

### Run PnO Experiment
```
  python src/run_pno.py --config PNO_config
```

### Run PtO Experiment
First run the prediction stage
```
  python src/run_conformal.py --config Predict_config
```

Then run the optimization stage
```
  python src/run_pto.py --config PtO_config
```

### Run Heuristic Experiment

First run the prediction stage
```
  python src/run_conformal.py --config Predict_config
```

Then run the heuristic allocation stage
```
  python src/run_heuristic.py --config Heuristic_config
```


*We will open-source the config files after acceptance.*