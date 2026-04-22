# Self-Pruning Neural Network Case Study

This project is my end-to-end solution for the Tredence AI Engineer case study on self-pruning neural networks.

The main idea is simple but practical: instead of training a dense model first and pruning it later, the model learns during training which connections are worth keeping. Each weight is paired with a learnable gate, and the training objective balances two goals at once:

- classify CIFAR-10 images well
- push unnecessary gates toward zero so weak connections are naturally removed

I built this as a clean, reproducible training pipeline with custom PyTorch modules, multi-lambda experiments, and auto-generated artifacts (metrics, report table, and gate distribution plot). The outcome is a visible sparsity-vs-accuracy trade-off that mirrors how compression decisions are handled in real deployment-focused ML workflows.

## What is included

- `self_pruning_case_study.py`
  - custom `PrunableLinear` layer
  - network built only with prunable linear layers
  - training loop with classification loss + sparsity regularization
  - evaluation across multiple lambda values
  - automatic report and plot generation

## How to run

1. Install dependencies:

```bash
pip install torch torchvision matplotlib numpy
```

2. Run the experiment:

```bash
python self_pruning_case_study.py --epochs 15 --lambdas 1e-6 5e-6 2e-5
```

3. Check generated outputs inside `outputs/`:

- `outputs/REPORT.md`
- `outputs/results.json`
- `outputs/best_model_gate_distribution.png`
- `outputs/best_model.pt`

## Submission checklist

- Resume PDF
- GitHub repository link containing this project
- Any additional GitHub/portfolio links requested in the email

## Notes

The script writes the short report after training, using your actual run metrics. This keeps the analysis honest and reproducible.
