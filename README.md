# S4RL: Structured SSM Reinforcement Learning for UAV Tracking and Avoidance under Partial Observability

The implementation of S4RL: Structured SSM Reinforcement Learning for UAV Tracking and Avoidance under Partial Observability.


## Installation
### Networks are trained using PyTorch 1.13.1 and Python 3.7.
```bash
pip install -r requirements.txt
```

## Train
### The scenario of L=16, P=0.5：
```bash
bash scripts/run_train.sh 16 0.5 s4_sac
```
### By adjusting the observation sequence length (L) and information dropout probability (P), you can train models in various scenarios with different difficulty levels:
```bash
bash scripts/run_train.sh [L] [P] [algorithm]
```
Training results will be saved in the results/[algorithm]_L[L]_P[P] directory.

## Evaluation
### The scenario of L=16, P=0.5：
```bash
bash scripts/run_eval.sh 16 0.5 s4_sac
```
Evaluation results (eval_summary_all_seeds.txt) will be outputted to the results/[algorithm]_L[L]_P[P] directory.

## Ablation
### The ablation configuration in configs/agent.yaml
The key: "ssm_layers", "s4_rank", "init_scheme"
```bash
bash scripts/run_train.sh 16 0.5 ablation
```
```bash
bash scripts/run_eval.sh 16 0.5 ablation
```



