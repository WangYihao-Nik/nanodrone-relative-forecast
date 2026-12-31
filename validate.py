"""Hold out complete runs of each type in training, never the scored split."""
import sys
import numpy as np
import nonlinear_benchmarks as nb
from model import train_model, forecast
from score import evaluate

train, _ = nb.NanoDrone(dir_placement=sys.argv[1] if len(sys.argv)>1 else None)
del _
fit=[d for d in train if not d.name.endswith('run4')]
val=[d for d in train if d.name.endswith('run4')]
assert len(fit)==9 and len(val)==3
net=train_model(fit)
d=val[0]
u=d.u[np.arange(8)[:,None]+np.arange(50)].copy()
a=forecast(net,d.y[:8],u)
u[:,20:]=0.
b=forecast(net,d.y[:8],u)
assert np.allclose(a[:,:20],b[:,:20],rtol=0.,atol=1.e-8)
print("Causality check passed")
results=[]
for d in val:
    row=evaluate(net,d)
    results.append(row)
    print(d.name, row.round(6),flush=True)
print("Average",np.mean(results,axis=0).round(7))

