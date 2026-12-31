"""Evaluate every valid 50-sample window of a prerecorded trajectory.

Upstream stores y[t+1] in row t of the truth table. compute_errors then
shifts this table by 1-h. The second check below retains every valid start,
including the last h-1 starts discarded by the short truth table.
"""
import numpy as np
import pandas as pd
from nonlinear_benchmarks.nanodrone_error_metrics import compute_errors, compute_simerr
from model import forecast

columns = "x y z vx vy vz qx qy qz qw wx wy wz".split()


def evaluate(networks, d):
    n=len(d.u)-50
    u=d.u[np.arange(n)[:,None]+np.arange(50)]
    result=forecast(networks,d.y[:n],u)
    assert result.shape==(n,50,13) and np.isfinite(result).all()
    assert np.max(np.abs(np.linalg.norm(result[:,:,6:10],axis=-1)-1))<1.e-9
    # Only the scoring stage has access to the corresponding future states.
    table={k:d.y[1:,i] for i,k in enumerate(columns)}
    for h in range(1,51):
        for i,k in enumerate(columns):
            table[k+"_pred_h"+str(h)]=np.pad(result[:,h-1,i],(0,49),constant_values=np.nan)
    df=pd.DataFrame(table)
    original=compute_simerr(compute_errors(df.iloc[:n],50))
    complete=compute_simerr(compute_errors(df,50))
    return np.array([original,complete])

