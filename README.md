# Assignments 3 and 4 (combined): The Doorbell That Reads Your Hand

**AI255TBD Edge AI · Module 3 (Quantised Model Deployment) and Module 4 (Motion Model and Hardware Analysis)**
Team of four · one ESP32-S3-DevKitC-1 N16R8 per team

**Last date of submission: Sunday 13 December 2026, 11:59 PM.** How to submit is at the end of this file.

> **Assignments 3 and 4 are combined into one experiment, to reduce your workload.** Instead of
> building two separate projects, you follow one model all the way: Assignment 3 is making it
> small and putting it on the board (tasks 1 to 6), and Assignment 4 is finding out what the
> hardware does to it (tasks 7 to 9). One notebook, one sketch, one submission, marked
> against both assignments.

Your team is building a smart doorbell with a motion sensor. Visitors don't press a button;
they gesture at it. A 6-axis motion sensor (accelerometer and gyroscope, like an MPU6050),
read 50 times a second, and a small neural network running **on the ESP32-S3**, with no
cloud, must recognise six gestures:

| gesture | means at the door |
|---|---|
| idle | nobody there |
| wave | ring the bell |
| circle | leave a message |
| shake | urgent |
| knock | knock-knock |
| tilt | do not disturb |

The chip is small. You will train the model, **build your own quantiser** to make it small,
compare **post-training quantisation (PTQ)** with **quantisation-aware training (QAT)**, put
it on the board, and then find out what the hardware does to it: **where the model lives in
memory** and **what code runs it**.

> **Read this first.** This kit is a template. It was tested, but your laptop, your
> Python version, your board and your cable are not the ones it was tested on, so
> **things will break**. That is part of the work. When something fails, read the error,
> ask an LLM, try a fix, and write down what happened. The sensor data is synthetic. Do not
> chase accuracy: **understanding what happens to the numbers, from float to integers to
> the chip, is the whole point.**

**Find your team number in `TEAMS.csv`.** Your data is made from that number, so always use
your own number.

---

## 1. What is in this folder

| File | What it is | Do you edit it? |
|---|---|---|
| `doorbell_gesture.ipynb` | The notebook, in nine tasks. Everything happens here except the board steps. | **Yes: four TODOs** |
| `team_motion.py` | Your team's sensor data: 600 training windows and **120 held-out test windows**. Each window is 2 s = 100 samples x 6 channels, raw int16. | No |
| `export_model.py` | Turns one of your saved models (`.npz`) into `doorbell_gesture/model.h`, and checks it. | No |
| `doorbell_gesture/` | The board sketch. `mlp.h` is the code that runs your model: **read it**, it is short. | You should not need to |
| `board_link.py` | Talks to the board. | You may extend it |
| `run_on_board.py` | Every board measurement for the model that is on the board right now. | No |

The sketch comes with a **demo model** (`demo`) already inside, so you can check the board
works before you train anything. It is only for that check: everything you report must come
from your own models, and `INFO` shows which model the board is running.

---

## 2. Set up

1. Python 3.10 to 3.12, then:
   ```
   pip install numpy pyserial matplotlib torch jupyter
   ```
   The notebook also runs in **Google Colab** (upload it and `team_motion.py`). Download the
   `.npz` files it saves; the board steps need them on your laptop.
2. Arduino IDE with **esp32 by Espressif Systems 3.x**. No extra library: ESP-NN comes with it.
3. Open `doorbell_gesture/doorbell_gesture.ino`. In **Tools**, set:
   - Board: **ESP32S3 Dev Module**
   - USB CDC On Boot: **Enabled**
   - PSRAM: **OPI PSRAM**
4. Upload, then check:
   ```
   python board_link.py ports
   python board_link.py --port <PORT> info
   python run_on_board.py --team <your team> --port <PORT>
   ```
   You should see `model demo`, then accuracy and timing lines. Do this **on day one**, so
   board problems do not surprise you at the end.

---

## 3. The nine tasks

Open `doorbell_gesture.ipynb`, set `TEAM`, and work in order. Questions marked **Q** go in
your report.

1. **The sensor.** Plot one window of each gesture and describe what you see.
2. **The float model** (given). An MLP, 600 -> 64 -> 32 -> 6, about 41,000 parameters.
   Its accuracy is the baseline for everything after.
3. **Your quantiser** (TODOs 1 to 3). Symmetric per-tensor weights, calibrated activation
   ranges, an int32 bias, and an **integer-only forward pass**: the same maths the board runs.
   At 8 bits it must agree with the float model. If it does not, find the bug before going on.
4. **How low can you go?** PTQ at 8, 6, 4, 3 and 2-bit weights. Predict first, then measure.
5. **The rescue** (TODO 4). `fake_quant` with the straight-through estimator, then
   quantisation-aware training. One plot of PTQ and QAT against bits.
6. **Onto the board.** Four models: `float`, `ptq8`, `ptq2`, `qat2`. For each one:
   ```
   python export_model.py model_ptq8.npz
   (upload doorbell_gesture/doorbell_gesture.ino)
   python run_on_board.py --team <your team> --port <PORT>
   ```
   `run_on_board.py` streams your 120 test windows to the board as if they came from the
   sensor, records every answer, and runs all the timing experiments for tasks 7 and 8.
   It saves `results_<model>.json`. You also check that the board gives the **same answers
   as your own `int_forward`**.
7. **Where does the model live?** The weights in **flash**, then copied to **internal SRAM**,
   then to **PSRAM**, each timed warm (cache full) and cold (cache emptied first). Which
   models fit where, and why the times differ.
8. **Faster maths.** For int8 models, three kernels: your plain loop (`c`), Espressif's
   ESP-NN in portable C (`ansi`), and ESP-NN using the S3's vector instructions (`simd`).
   Speed-up, and why the answers are not always identical.
9. **The verdict.** One table and one plot: every version against size, speed and accuracy.
   Which would you ship, with which placement and kernel, and why?

You can also try the board by hand: `python board_link.py --port <PORT> send "PLACE psram"`,
`send "KERNEL simd"`, `send "BENCH n=500 cold=1"`. The commands are listed at the top of
`doorbell_gesture.ino`.

> **Clues.** Re-running the notebook gives exactly the same models, so board results stay
> valid; if you change anything before task 6, export and measure all four again. The
> board's timings change from run to run: run the script twice and see how much. Before you
> look at task 7 and 8 results, ask an LLM to predict them, and write the prediction down.

---

## 4. What to hand in

Submit through the Google Form that will be posted on Classroom, by
**Sunday 13 December 2026, 11:59 PM**.

1. **A short video (3 to 5 minutes)**, shared from Google Drive with "anyone with the link":
   the board running at least `ptq2` and `qat2`, `INFO` showing each, and `run_on_board.py`
   finishing. Every team member speaks for part of it.
2. **A PDF report** with:
   - the four plots from the notebook (PTQ vs QAT, placement, verdict, and your gesture plot)
     and the tables from tasks 6 to 9
   - your answers to Q1 to Q13
   - your four TODO functions, explained line by line in your own words
   - what broke, and how you fixed it
   - an LLM log: what you asked, what it said, and where it was wrong
   - who did what
3. **A GitHub link** with your notebook (with outputs), the four `.npz` models, the four
   `results_*.json` files, and the sketch exactly as you uploaded it.

Any one of you may be asked to explain any step: what a scale is, why the bias is int32,
what the straight-through estimator does, why cold runs are slower, and what SIMD means.

---

## 5. When things break

| You see | Try |
|---|---|
| `NotImplementedError: TODO ...` | A TODO you have not written yet. |
| An assert in a check cell fails | Read the message: usually a dtype (`Wq` must be `int8`, `bq` must be `int32`) or a value out of range. |
| int8 PTQ is far below float at 8 bits | A bug in your quantiser. Compare `Wq * w_scale` with `W`; check the bias units; cast to int32 before multiplying. |
| `export_model.py` refuses your file | Its message names the array and the problem. Fix the function that made it. |
| `no PONG` | Wrong port, a charge-only cable, or the sketch is not uploaded. Check USB CDC On Boot is Enabled. |
| `ERR place=sram ... not enough free memory` | That is a result, not a bug: write down how much was needed and how much was free. |
| `ERR ... float model: ESP-NN only runs int8 layers` | Also a result. `run_on_board.py` skips it for you. |
| `cold=1 needs PSRAM` | Set Tools > PSRAM: OPI PSRAM and upload again. |
| The board and your `int_forward` disagree with kernel `c` | Did you upload after exporting? Does `INFO` show the model you think? Did you re-run training after measuring? |
| PyTorch will not install | Use Colab for the notebook. Only the board steps need your laptop. |
