# Frame-relative recurrent ensemble

Yihao WANG · Offline Nano-Drone benchmark

## Test results

Each column sums the mean error at horizons 1 to 50. Lower values are better. The final line averages the three runs equally.

| Held-out trajectory | Position | Velocity | Orientation | Angular velocity |
| --- | ---: | ---: | ---: | ---: |
| Melon 1 | 2.1854068 | 7.8805406 | 3.2813119 | 16.6463131 |
| Melon 2 | 2.2512882 | 8.1649809 | 3.3542982 | 18.1294266 |
| Melon 3 | 2.5141079 | 8.5810694 | 3.4904037 | 18.4956686 |
| **Mean** | **2.31693434** | **8.20886361** | **3.37533791** | **17.75713610** |

## What the model sees

For each start t we provide the recorded state at t and a window of 50 motor readings. Each output depends only on the initial state and the input prefix ending one sample before the predicted state. No later measured state enters the prediction. Every new window starts from its own measured state. The numbers describe short, overlapping windows.

Work in the axes of the initial orientation. A constant-velocity extrapolation supplies the reference for translation. The network estimates the remaining displacement, velocity change, relative rotation vector and angular velocity. Composing the predicted rotation with the initial orientation produces a unit quaternion. These choices remove dependence on absolute position and reduce dependence on heading.

Two gated recurrent networks with hidden width 48 share the training windows but use distinct random seeds and different amounts of input bias augmentation. Reflection augmentation transforms vectors and angular quantities with the appropriate signs. We average their outputs in the relative representation before converting back. Training uses AdamW, a smooth absolute error on scaled targets, a stride of three samples, batches of 128 and 1,900 updates per network. Training took 122.51 seconds in one run on an AMD Ryzen 7 H 260 CPU with one PyTorch thread. Time and last digits may vary.

## Development and limitations

The development split excluded run 4 from each training family. Fitting on the other nine runs yielded 1.0960812, 5.4829994, 2.4672826 and 17.1031035 on the three excluded runs. The training families recur in this split. A separate exploratory variant that withheld an entire family had considerably larger errors. The final configuration was fixed before evaluating the official held-out runs. No test labels were used for fitting or model selection. The results provide no evidence for performance on longer sequences, other platforms or closed-loop operation.

## Scoring check

The [upstream example](https://github.com/idsia-robotics/nanodrone-sysid-benchmark/blob/2d921b57d166fe2debe08a5d39bd07297c5abc39/test/test_naive.py) pairs row t with the next measured state. The primary calculation follows that convention with N − 50 rows and the [reference metric](https://github.com/MaartenSchoukens/nonlinear_benchmarks/blob/f9fb3883086870a27b31917ccde1f78c95d53cb2/nonlinear_benchmarks/nanodrone_error_metrics.py). For horizon h the shift in compute_errors leaves N − 50 − h + 1 comparisons.

As a cross-check, appending ground truth to the end of the scoring table keeps all N − 50 valid starts at every horizon, with the same forecasts. This gives 2.30646121, 8.17424889, 3.35918574 and 17.69166185. The check is included to make alignment explicit. Use the first table for comparison with the reference code.

## Credits

Busetto, R., Cereda, E., Forgione, M., Maroni, G., Piga, D. and Palossi, D. (2026). Nonlinear system identification for a nano-drone benchmark. Control Engineering Practice, 172, 106871. [Benchmark and dataset](https://www.nonlinearbenchmark.org/benchmarks/nano-drone).
