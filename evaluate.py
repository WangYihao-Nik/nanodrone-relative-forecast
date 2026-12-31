"""Frozen offline benchmark evaluation. The rows are reported in the
reference-code convention and the all-valid-starts convention respectively.
"""
import sys
from time import perf_counter
import numpy as np
import nonlinear_benchmarks as nb
from model import train_model
from score import evaluate

train, test=nb.NanoDrone(dir_placement=sys.argv[1] if len(sys.argv)>1 else None)
assert len(train)==12 and len(test)==3
t=perf_counter()
net=train_model(train)
print("Training time, seconds",round(perf_counter()-t,2),flush=True)
results=[]
for d in test:
    row=evaluate(net,d)
    results.append(row)
    print(d.name,row.round(7),flush=True)
print("Average",np.mean(results,axis=0).round(8))

