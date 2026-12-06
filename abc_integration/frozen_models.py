"""Load the locally staged frozen model set without fitting or simulation."""
import json
from pathlib import Path
import numpy as np
from .forecast_loader import sha256_file

def _record(root,model,seed):
    root=Path(root); manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    matches=[x for x in manifest['models'] if x['model']==model and x.get('seed')==seed]
    if len(matches)!=1: raise ValueError('Unknown frozen model identity')
    record=matches[0];path=(root/record['file']).resolve()
    if root.resolve() not in path.parents:raise ValueError('Model path escapes staging directory')
    if sha256_file(path)!=record['sha256']:raise ValueError('Frozen model hash mismatch')
    return record,path

def load_garch(root):
    """Return frozen parameters and the last training state; no refit."""
    _,path=_record(root,'A',None); fit=json.loads(path.read_text(encoding='utf-8'))
    return np.asarray(fit['parameters'],dtype=np.float64),dict(fit['state'])

def next_garch_distribution(parameters,state):
    mu,omega,alpha,gamma,beta,nu=parameters
    eps=state['epsilon0'];var=omega+(alpha+gamma*(eps<0))*eps**2+beta*state['h0']
    if not np.isfinite(var) or var<=0:raise ValueError('Invalid conditional variance')
    return float(mu/100),float(np.sqrt(var)/100),float(nu)

def load_neural(root,model,seed):
    """Requires the original research source and compatible TensorFlow environment."""
    if model not in ('B','C') or seed not in (101,202,303):raise ValueError('Unknown identity')
    record,path=_record(root,model,seed)
    meta=json.loads((path.parent/'training.json').read_text(encoding='utf-8'))
    if (meta['kind'],meta['seed'],meta['learning_rate'],meta['checkpoint_sha256']) != (model,seed,record['learning_rate'],record['sha256']):raise ValueError('Metadata mismatch')
    from dgp_extension.neural.model import build_model,NeuralGenerator
    net=build_model(model,seed,1e-5);net.load_weights(path)
    return NeuralGenerator(model,net.get_weights(),meta['feature_mean'],meta['feature_std'],meta['fixed_mean_decimal'],meta['nu'])
