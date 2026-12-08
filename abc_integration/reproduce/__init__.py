"""Algorithm reproduction for S3 and S4 mixture weights (NumPy only).

Separate from ordinary loading: the frozen weights and row maps are delivered as data, so the
team workflow never needs to run these functions. They document and reproduce the frozen rules:

* ``windows``: causal twenty-completed-forecast histories.
* ``s3_weights``: inverse historical five-day Energy Score weights.
* ``energy``: exact Energy Score decomposition ES(w) = a'w - 0.5 w'Dw of a probability mixture.
* ``s4_qp``: direct simplex minimization of the averaged historical objective.
"""
