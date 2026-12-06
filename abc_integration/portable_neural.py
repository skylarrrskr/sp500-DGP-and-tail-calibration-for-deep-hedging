"""NumPy-only inference for frozen B/C networks (no TensorFlow, no research source tree).

``features`` and ``PortableNeuralGenerator.predict`` are verbatim copies of the arithmetic in the
research project's ``dgp_extension/neural/model.py`` (``features`` and ``NeuralGenerator.predict``):
float32 normalized features, two tanh layers, std = 0.01*softplus(raw), and for C mean = 0.01*raw.
No floor, clipping or rejection. Weights are read from a NumPy ``weights.npz`` exported from the
official Keras checkpoint and verified against it; see ``tools/stage_portable_models.py``.

Scope: one-step conditional distribution given an explicitly supplied 20-return history. This
module does not simulate paths. Parity with the original environment is verified bitwise on
synthetic inputs in the research environment; parity under other NumPy/BLAS builds must be
checked with ``check_reference`` against the staged synthetic reference outputs.
"""
import json
from pathlib import Path

import numpy as np

from .forecast_loader import sha256_file

LOOKBACK = 20
WEIGHT_KEYS = ('w0', 'w1', 'w2', 'w3', 'w4', 'w5')


def features(history):
    h = np.asarray(history, dtype=np.float64)
    if h.ndim == 1: h = h[None, :]
    if h.ndim != 2 or h.shape[1] < LOOKBACK or not np.isfinite(h).all():
        raise ValueError("History must contain at least 20 finite returns per path")
    x = h[:, -LOOKBACK:]
    return np.column_stack((x, np.std(x[:, -5:], axis=1), np.std(x, axis=1)))


class PortableNeuralGenerator:
    def __init__(self, kind, weights, feature_mean, feature_std, fixed_mean, nu):
        if kind not in ('B', 'C'):
            raise ValueError('kind must be B or C')
        self.kind=kind; self.weights=[np.asarray(w,dtype=np.float32) for w in weights]
        self.feature_mean=np.asarray(feature_mean,dtype=np.float32); self.feature_std=np.asarray(feature_std,dtype=np.float32)
        self.fixed_mean=float(fixed_mean); self.nu=float(nu)

    def predict(self, histories):
        x=((features(histories)-self.feature_mean)/self.feature_std).astype(np.float32)
        w=self.weights
        x=np.tanh(x@w[0]+w[1]); x=np.tanh(x@w[2]+w[3]); out=x@w[4]+w[5]
        std=0.01*np.logaddexp(0.0,out[:,0].astype(np.float64))
        mean=np.full(len(std),self.fixed_mean) if self.kind=='B' else .01*out[:,1].astype(np.float64)
        if not np.isfinite(std).all() or not np.isfinite(mean).all() or np.any(std<=0):
            raise FloatingPointError("Invalid conditional neural distribution; no clipping")
        return mean,std


def load_portable_neural(model_dir, *, expected_weights_sha256, expected_kind=None, expected_seed=None):
    """Load ``weights.npz`` + ``training.json`` from one staged model directory."""
    model_dir = Path(model_dir)
    if sha256_file(model_dir / 'weights.npz') != expected_weights_sha256:
        raise ValueError('Portable weight file SHA-256 mismatch')
    meta = json.loads((model_dir / 'training.json').read_text(encoding='utf-8'))
    if expected_kind is not None and meta['kind'] != expected_kind:
        raise ValueError('Model kind mismatch')
    if expected_seed is not None and int(meta['seed']) != int(expected_seed):
        raise ValueError('Model seed mismatch')
    with np.load(model_dir / 'weights.npz', allow_pickle=False) as z:
        if set(z.files) != set(WEIGHT_KEYS):
            raise ValueError('Unexpected weight archive fields')
        weights = [z[k] for k in WEIGHT_KEYS]
    if any(w.dtype != np.float32 for w in weights):
        raise ValueError('Frozen weights must be float32')
    return PortableNeuralGenerator(meta['kind'], weights, meta['feature_mean'], meta['feature_std'],
                                   meta['fixed_mean_decimal'], meta['nu'])


def check_reference(generator, reference_npz):
    """Compare predictions on staged synthetic histories with original-environment outputs."""
    with np.load(reference_npz, allow_pickle=False) as z:
        hist, mean0, std0 = z['histories'], z['mean'], z['std']
    mean, std = generator.predict(hist)
    return {'bitwise_equal': bool(np.array_equal(mean, mean0) and np.array_equal(std, std0)),
            'max_abs_mean_diff': float(np.max(np.abs(mean - mean0))),
            'max_abs_std_diff': float(np.max(np.abs(std - std0))),
            'max_rel_std_diff': float(np.max(np.abs(std - std0) / std0)),
            'rows': int(len(hist)), 'numpy': np.__version__}
