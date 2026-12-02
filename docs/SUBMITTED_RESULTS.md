# Reported and reference performance

The NeuroImage manuscript reports mode-balanced R² of 0.7962, pooled R² of 0.8653 and direction accuracy of 95.93% (259/270). Its regression and direction results were produced by the respective original full-Development refits.

The unified F9 reference checkpoint is a new fit using the same fixed Development and Holdout memberships. The direction-head dropout was fixed at 0.25 before evaluation. The reference training used 2,422 Development entries, seed 8043, 38 epochs and a single learning rate reduction after epoch 31. Five locked folds from Development repeat 3 were used to characterize the fixed configuration. The final refit used all Development entries and its own Development-fitted scalers.

The reference checkpoint produced mode-balanced R² of 0.8002, pooled R² of 0.8688 and direction accuracy of 97.41% (263/270) in one evaluation of the 270 Fixed Holdout movement-epoch entries. These scores apply to the study partition and its movement-epoch unit. Both outputs derive from the same model state. The reference was trained in Google Colab on a Tesla T4 with Python 3.13.16, PyTorch 2.14.1+cu130, NumPy 2.4.6, SciPy 1.16.3 and scikit-learn 1.6.1.

See the [reference checkpoint guide](reference_checkpoint.md) for loading, inference and metric calculation.

The partition unit is a movement epoch. All windows from one epoch stay together, while the partition does not enforce grouping by physical trial or recording session. Interpret the reported scores as movement-epoch decoding within the recorded sessions.
