# The Doorbell That Reads Your Hand
## Team 9 | AI255TBD Edge AI | Combined Assignments 3 and 4

A gesture-controlled smart doorbell prototype that classifies motion locally on an ESP32-S3. This project follows the model from training and quantisation in Python through deployment and hardware benchmarking on the board.

**Assignment deadline in the brief:** Sunday, 13 December 2026, 11:59 PM.

## Team

| Team member | USN |
|---|---|
| Meghana | 1RV24CI067 |
| Keshamreddy Harshitha | 1RV24CI052 |
| Kavyashree | 1RV24CI051 |
| Dhanush M | 1RV24CI029 |

All four members worked together on understanding the sensor data, training and quantising the models, testing on the ESP32-S3, analysing results, and preparing the documentation and demonstration.

## What the project does

The model recognises six gestures using six-axis motion data from an accelerometer and gyroscope. Each input window contains 100 samples across six channels, representing two seconds of data at 50 Hz.

| Gesture | Doorbell meaning |
|---|---|
| `idle` | Nobody there |
| `wave` | Ring the bell |
| `circle` | Leave a message |
| `shake` | Urgent |
| `knock` | Knock-knock |
| `tilt` | Do not disturb |

The Team 9 dataset contains 600 training windows and 120 held-out test windows. The neural network is a small MLP with the structure `600 → 64 → 32 → 6`.

## Results at a glance

### Accuracy

| Model | Weight precision | Test accuracy |
|---|---:|---:|
| Float baseline | 32-bit | 89.2% |
| PTQ | 8-bit | 89.2% |
| PTQ | 2-bit | 51.7% |
| QAT | 2-bit | 88.3% |

The 8-bit PTQ model retained the float model's accuracy in this experiment. Reducing PTQ directly to 2 bits caused a large accuracy drop. QAT recovered most of that loss.

### Python and ESP32-S3 prediction agreement

The board's plain C kernel matched the notebook's integer forward pass on all 120 held-out windows for each model.

| Model | Accuracy | C kernel matches |
|---|---:|---:|
| Float | 89.2% | 120/120 |
| PTQ8 | 89.2% | 120/120 |
| PTQ2 | 51.7% | 120/120 |
| QAT2 | 88.3% | 120/120 |

The ESP-NN ANSI and SIMD kernels did not always match the plain C predictions. Agreement with C was 108/120 for PTQ2 and 118/120 for QAT2, due to small numerical differences in fixed-point requantisation and rounding.

### Memory placement

Warm plain-C inference timings measured on the ESP32-S3. Times are in microseconds.

| Model | Flash | Internal SRAM | PSRAM |
|---|---:|---:|---:|
| Float | 6457.2 | 2241.5 | 3971.2 |
| PTQ8 | 3886.2 | 3256.7 | 3697.8 |
| PTQ2 | 3885.4 | 3255.7 | 3696.8 |
| QAT2 | 3885.5 | 3256.0 | 3696.7 |

For these measurements, internal SRAM was the fastest placement for the float and quantised models. PSRAM was slower than SRAM, and flash was slower still in these runs. Warm and cold measurements were close, so the report discusses the measured differences rather than assuming a large cold-cache penalty.

### Kernel performance

Approximate warm timings for the quantised models:

| Kernel | Time | Speed-up over plain C |
|---|---:|---:|
| Plain C | 3256 µs | 1.00× |
| ESP-NN ANSI | 2234 µs | 1.46× |
| ESP-NN SIMD | 749 µs | 4.35× |

SIMD was the fastest kernel in these tests. The notebook and report discuss why optimised fixed-point arithmetic can produce slightly different predictions from the plain C reference.

## Model file sizes

| File | Size |
|---|---:|
| `model_float.npz` | 165,446 bytes |
| `model_ptq8.npz` | 45,308 bytes |
| `model_ptq2.npz` | 45,308 bytes |
| `model_qat2.npz` | 45,308 bytes |

**Note:** The current quantised exports store weights in byte-sized storage. The smaller 2-bit packed size shown in the notebook is a theoretical packed representation; the current exported files do not yet implement that four-weights-per-byte storage reduction.

## Which model would we ship?

Our current recommendation is **PTQ8 placed in internal SRAM and run with the ESP-NN SIMD kernel**. It retained the float baseline's 89.2% test accuracy, has a much smaller model file than the float model, and achieved about 749 µs inference with SIMD in our measurements.

QAT2 is also a strong result at 88.3% accuracy. However, because the current export still stores each quantised weight in a byte, it does not yet achieve the theoretical 2-bit packed file-size reduction.

## Repository contents

- `doorbell_gesture.ipynb` — notebook with task code and outputs.
- `team_motion.py` — Team 9 motion dataset source.
- `model_float.npz`, `model_ptq8.npz`, `model_ptq2.npz`, `model_qat2.npz` — four model files.
- `results_float.json`, `results_ptq8.json`, `results_ptq2.json`, `results_qat2.json` — board result files.
- `doorbell_gesture/doorbell_gesture.ino` — ESP32-S3 Arduino sketch.
- `doorbell_gesture/mlp.h` and `doorbell_gesture/model.h` — inference code and exported model header.
- `board_link.py` — serial communication with the board.
- `export_model.py` — exports a saved model to `doorbell_gesture/model.h`.
- `run_on_board.py` — sends held-out test windows to the board and records results.
- `gestures.png`, `ptq_vs_qat.png`, `placement.png`, `verdict.png` — the four project plots.

## Setup and running

Use Python 3.10–3.12. Install the packages used by the project:

```powershell
pip install numpy pyserial matplotlib torch jupyter
```

Run `doorbell_gesture.ipynb` from top to bottom.

For board testing, connect the ESP32-S3 and use the correct serial port. The examples below use `COM3`; change it if Windows assigns a different port.

Check the board:

```powershell
python .\board_link.py --port COM3 info
```

Export a model, for example PTQ8:

```powershell
python .\export_model.py .\model_ptq8.npz
```

Open `doorbell_gesture/doorbell_gesture.ino` in Arduino IDE, select the ESP32-S3 board and settings from the assignment brief, and upload the sketch. Check `INFO` again to confirm the model currently loaded on the board.

Run the board test:

```powershell
python .\run_on_board.py --team 9 --port COM3
```

The script streams the 120 held-out test windows to the board and saves a `results_<model>.json` file for the model currently loaded.

## Project plots

The repository includes the four plots required for the report:

1. `gestures.png`
2. `ptq_vs_qat.png`
3. `placement.png`
4. `verdict.png`

## Notes

- The sensor dataset is synthetic, as specified in the assignment.
- The PTQ2 accuracy drop is reported as an experimental result.
- Differences between plain C and ESP-NN predictions are reported rather than hidden.
- Check the board's `INFO` output after uploading a model so the model being tested is clear.
