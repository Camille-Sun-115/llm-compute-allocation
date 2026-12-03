"""Shared numerical utilities. All N/D variables with suffix _B use 1e9 units."""
from pathlib import Path
import json
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get('LLM_COMPUTE_DATA_DIR') or ROOT.parent / 'real_attachments').expanduser()
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)
SEED = 20260924

def save_json(name, obj):
    def default(x):
        if isinstance(x, np.ndarray): return x.tolist()
        if isinstance(x, np.generic): return x.item()
        if isinstance(x, Path): return str(x)
        raise TypeError(type(x).__name__)
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=default), encoding='utf-8')

def csv(name, rows):
    frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    frame.to_csv(OUT / name, index=False)
    return frame

def metrics(y, pred):
    y, pred = np.asarray(y).ravel(), np.asarray(pred).ravel()
    m = np.isfinite(y) & np.isfinite(pred)
    y, pred = y[m], pred[m]
    return dict(n=len(y), rmse=float(np.mean((y-pred)**2)**.5),
                mae=float(np.mean(abs(y-pred))),
                r2=float(1-np.sum((y-pred)**2)/np.sum((y-y.mean())**2)),
                spearman=float(spearmanr(y,pred).statistic))

def classic(theta, n, d):
    e,a,b,alpha,beta=theta
    return e+a*np.asarray(n)**(-alpha)+b*np.asarray(d)**(-beta)

def generalized(theta, quality_theta, n, d, q, mixture_shift=0., transfer=1.):
    e,a,b,alpha,beta=theta
    kn,kd=quality_theta
    return e+a*np.asarray(n)**(-alpha)*np.exp(kn*(1-np.asarray(q))) + b*np.asarray(d)**(-beta)*np.exp(kd*(1-np.asarray(q))+transfer*mixture_shift)
