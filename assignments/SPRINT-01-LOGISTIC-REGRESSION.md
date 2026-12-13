# Sprint 1 Lab — Supervised Learning with Logistic Regression

**Track:** Shared / AI Engineer  
**Estimated effort:** 12 member-hours for implementation, peer review, and readout  
**Dependencies:** Python 3.12+, NumPy, Pytest, Ruff; no network, model API, cloud account, GPU, or paid service required.

## Objective

Build and evaluate a small binary classifier on a deterministic synthetic dataset. Implement logistic regression and its training loop with NumPy, then compare the result with a trusted scikit-learn baseline. Explain how the data, objective, optimization, and metrics relate to each other.

The Guild member owns the model implementation and analysis. Use a reviewer to challenge the assumptions and verify the evaluation design.

## Learning outcomes

By the end, the implementer should be able to:

- Express a linear model as a matrix operation and explain the dimensions of each term.
- Convert a logit to a probability and explain the role of the sigmoid function.
- Derive binary cross-entropy and its gradient for logistic regression.
- Implement batch gradient descent with a bias term and L2 regularization.
- Prevent leakage by fitting preprocessing only on training data.
- Explain why accuracy alone can hide poor minority-class recall.
- Compare a hand-built model with a library baseline using a reproducible experiment.

## Technical requirements

- Generate a deterministic, mildly imbalanced two-class dataset locally; do not download a dataset.
- Keep data generation, splitting, preprocessing, model, metrics, and experiment orchestration in separate, testable functions or modules.
- Create stratified train, validation, and test partitions using a fixed random seed. Report their class counts.
- Fit feature means and scales from the training partition only, then apply those values to validation and test data.
- Implement with NumPy: linear logits, numerically stable sigmoid, binary cross-entropy, batch gradients, configurable learning rate and epoch count, and L2 regularization that does not penalize the bias.
- Use the validation partition to choose a decision threshold or justify the default 0.5 threshold. Evaluate the test set once after choices are fixed.
- Report confusion matrix, precision, recall, F1, and accuracy. Define behavior for a zero denominator.
- Compare against `sklearn.linear_model.LogisticRegression` with compatible preprocessing and a documented regularization setting. Do not use scikit-learn to implement the primary model.
- Keep results reproducible from a single documented command. Do not store generated datasets or environment-specific credentials.

## Implementation tasks

1. Sketch the data flow and write down tensor/vector shapes before coding.
2. Derive the binary cross-entropy gradient and record the derivation in the experiment report.
3. Implement deterministic data generation and stratified splits.
4. Implement training-only standardization and tests proving validation/test data do not influence fitted statistics.
5. Implement logistic regression, stable loss, gradient descent, and configurable regularization.
6. Add a finite-difference gradient check on a tiny fixture.
7. Implement metrics and test them on hand-computed examples, including a zero-denominator case.
8. Run a small learning-rate/regularization experiment using validation data; state the selection rule before examining test results.
9. Fit the scikit-learn reference and compare metrics and decision behavior.
10. Write the report and review it with a Guild peer.

## Architecture and experiment exercise

Draw the local experiment path:

`synthetic data → stratified split → train-only preprocessing → model fit → validation selection → frozen test evaluation → report`

For each stage, identify its input/output shape, random state, and failure checks. Explain what changes if the data distribution drifts, the positive class becomes rarer, or a threshold change trades precision for recall. State why this experiment does not establish production readiness.

## Role perspectives

All members build and review the same local project, then produce a small role-specific artifact. Rotate roles across sprints so everyone practices each perspective.

- **AI Engineer:** show the gradient derivation, NumPy implementation, scikit-learn comparison, and error analysis. Explain where the model makes mistakes and how the threshold changes outcomes.
- **Forward Deployed Engineer (FDE):** frame a hypothetical triage or prioritization workflow. Identify who uses the prediction, the cost of false positives and false negatives, what information is missing, and what evidence a stakeholder would need before a pilot.
- **AI Architect:** document the data flow, train/validation/test boundary, assumptions, failure modes, and limitations in a concise diagram or ADR. Explain why this baseline is or is not suitable for the stated workflow.
- **AI Platform Engineer:** make the run deterministic and offline, document dependency setup and one-command execution, test the package boundary, and note what packaging, monitoring, access control, and recovery would be needed before serving it.

These are review artifacts within the existing 12-hour estimate, not four separate implementations. No cloud deployment is part of Sprint 1; any later deployment decision belongs to a separately reviewed cloud-readiness step.

## Deliverables

- Runnable Python package or script with clear module boundaries.
- Pytest coverage for shapes, deterministic splits, preprocessing leakage, loss behavior, finite-difference gradients, optimizer convergence, and metrics.
- Ruff configuration and passing lint/format checks.
- Experiment report with the gradient derivation, dataset/split counts, hyperparameter selection rule, model/library comparison, confusion matrix and metrics, limitations, and reproducibility command.
- One architecture/data-flow diagram and peer review notes.
- Answers to the interview questions below.

## Acceptance criteria

- The documented command runs offline after dependency installation and reproduces the same split and metrics.
- The training objective decreases on the supplied deterministic fixture with a suitable learning rate.
- The finite-difference check agrees with the analytical gradient within a documented tolerance.
- Preprocessing statistics are fitted only on training data; tests fail if validation/test values alter them.
- Validation data is used for model/threshold choices; the test set is reserved for final reporting.
- All requested metrics are present and correct on hand-computed fixtures.
- The library baseline is evaluated on the same split and preprocessing policy, and differences are explained.
- Ruff and Pytest pass; a peer can run and review the experiment without cloud credentials or external data access.

## Interview questions

1. Why does logistic regression produce probabilities, and what does a logit represent?
2. Derive the gradient of binary cross-entropy for a sigmoid linear model.
3. What is data leakage? Give one example involving standardization and one involving the test set.
4. When can accuracy be misleading, and how do precision and recall change with the threshold?
5. What does L2 regularization do, and why might you exclude the bias term?
6. What evidence would you need before using this model in a customer-facing system?

## Suggested review split

One member implements the model and experiment; a second member reviews the math, leakage controls, tests, and report. Rotate the roles in later sprints. Guild members choose names and availability; this issue intentionally assigns nobody.
