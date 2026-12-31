# Offline nano-drone trajectory forecasting

Yihao WANG

A reproducible entry for the [Nano-Drone nonlinear identification benchmark](https://www.nonlinearbenchmark.org/benchmarks/nano-drone). The goal is to estimate the next half second of trajectory from a measured initial state and the recorded motor inputs. The evaluation uses archived data only.

## Reproduce

Use CPython 3.14 in a new environment. For the reported timing, use the CPU build of PyTorch and set OMP_NUM_THREADS and OPENBLAS_NUM_THREADS to 1.

    python -m pip install -r requirements.txt
    python validate.py
    python evaluate.py

The loader retrieves the [upstream v1.0 data](https://github.com/idsia-robotics/nanodrone-sysid-benchmark/releases/tag/v1.0) separately. Each script accepts an optional cache directory as the first argument. This repository contains only a method, evaluation scripts and documentation.

* validate.py sets aside entire runs within the training split. It checks that replacing later inputs leaves earlier predictions unchanged.
* evaluate.py fits the frozen configuration on all 12 training runs. It evaluates the three held-out trajectories. The first row of each output is the primary result. The second is a separate alignment check, described in [REPORT.md](REPORT.md).
* model.py fits the recurrent models and forecasts the trajectories. score.py adapts the predictions to the reference scoring functions.

See the report for scores, limitations and source credits. The results await independent review.
