# Machine Learning for Fault Diagnosis in the Tennessee Eastman Process

This project asks a simple question about a simulated chemical plant: **given the plant's 52 sensor and control readings, can a machine learning model tell whether the plant is running normally or has developed one of three specific faults, and how quickly can it tell after a fault begins?**

This README walks through what was done in the notebook (`tep_fault_diagnosis_reorganised.ipynb`) and why, so you know what to expect before reading the code.

---

## The data in one paragraph

The [Tennessee Eastman Process (TEP)](https://github.com/believe563/tennessee-eastman-profBraatz-database) is a standard benchmark for fault detection research. Every 3 minutes the simulation records 52 variables: 41 measured variables (`xmeas_1`–`xmeas_41`) and 11 manipulated variables (`xmv_1`–`xmv_11`). The full benchmark has 21 faults; this project uses **four classes only: Normal, Fault 1, Fault 2 and Fault 4**. Each class has one *training* sequence and one *test* sequence. In the test sequences, a fault starts at sample 160 (the first 160 samples are normal), which lets us measure how quickly a model reacts to a fault that begins mid-run.

---

## What we did, and why

**1. We set up the data and split it by time (Section 1).**
We loaded the four training and four test sequences and labelled them. We then split each training sequence into the first 80% for fitting and the last 20% for validation. We split *chronologically* rather than randomly because neighbouring samples in a process are strongly correlated; a random split would place near-identical samples on both sides and make the validation score look better than it deserves. The same split is used for every model.

**2. We trained two simple baselines first (Section 2).**
We fitted Logistic Regression (a linear model) and Random Forest (a nonlinear model) that classify each sample independently. We did this *before* anything fancy because a complex model is only worth its complexity if it beats a simple one. Both baselines scored essentially 100% on validation, which told us the four conditions are easy to separate, but also that validation alone cannot tell the models apart. So we deferred the real comparison to the test sequences.

**3. We asked which variables carry the signal (Section 3).**
Having a good classifier is not the same as understanding it. We looked at the problem from three angles, using training data only: Random Forest feature importance (what the model relies on), standardised mean differences (how far each fault's average sits from normal, in units of standard deviation), and time-series plots. This pointed to `xmeas_1` and `xmv_3` for Fault 1, `xmeas_10` and `xmv_6` for Fault 2, and `xmv_10` for Fault 4. The plots also showed that some signatures are sudden level shifts while others build up gradually, which motivated looking at *sequences* of samples rather than single rows.

**4. We cut the data into windows (Section 4).**
Temporal models need to see a stretch of history, so we sliced each sequence into overlapping windows of 50 consecutive samples (52 variables each), moving forward 5 samples at a time. We made the fitting/validation split *before* windowing so that no window straddles the boundary, and fitted the standardisation scaler on the fitting data only so no information leaks from validation or test data. Test windows are labelled by the majority class inside the window.

**5. We built two temporal models (Section 5).**
A **1D CNN** slides filters along the time axis to learn local temporal patterns, and a **GRU** reads the window step by step while keeping a memory of what it has seen. They use the same input, the same training settings (Adam, learning rate 0.001, batch size 32, 50 epochs) and the same seed procedure, so any difference between them comes from the architecture rather than the setup. Both reached perfect validation scores quickly. Because the validation set is small (41 overlapping windows), we treat that as a sanity check, not as proof of good generalisation.

**6. We tested all four models together on the test sequences (Section 6).**
This is the one place the test sequences are used for comparison, so every model faces the same protocol. Logistic Regression and Random Forest predict each sample directly, but the CNN and GRU predict *windows*. To compare fairly, we turned window predictions back into sample predictions by letting every window that covers a sample vote on its class. We then compared the models on accuracy and macro F1, looked at confusion matrices to see *which* classes get confused, and finally measured **detection delay**: how many samples after the fault starts it takes a model to give three correct fault predictions in a row. We added this last metric because a model can have excellent overall accuracy and still be slow to react at exactly the moment that matters in a real plant. We also counted false alarms (fault predictions before any fault begins).

**7. We checked whether the results depend on luck (Section 6.6).**
Neural network results change with the random starting weights. So we retrained the CNN and GRU with six different seeds. We did this because the gap between two models only means something if it is bigger than the run-to-run noise.

**8. We tried to understand the errors (Section 7).**
Nearly all remaining errors are fault samples predicted as Normal in the first stretch after onset, and Fault 2 is the hardest. We plotted the candidate variables around the onset to see whether that makes sense. For Fault 4, `xmv_10` jumps sharply and every model detects it almost immediately. For Fault 2, `xmv_6` and `xmeas_10` change gradually or noisily, which is consistent with models needing more samples before they commit. This is an interpretation consistent with the plots, not a proven physical mechanism.

**9. We summarised everything from stored predictions (Section 8).**
All final tables are computed from the saved predictions and exported as CSV files, so there are no hand-typed numbers that could drift out of sync with the code.

---

## What we found

On the 3,840 test samples (single run, seed 42):

| Model | Accuracy | Errors | Fault 1 delay | Fault 2 delay | Fault 4 delay |
|---|---|---|---|---|---|
| Logistic Regression | 99.09% | 35 | 6 | 15 | 0 |
| Random Forest | 97.89% | 81 | 2 | 12 | 0 |
| 1D CNN | 99.35% | 25 | 5 | 20 | 0 |
| GRU | 98.96% | 40 | 0 | 15 | 25 |

(Delays are in samples; one sample is 3 minutes.)

The main takeaways:

- **A simple linear model is already a strong baseline.** The four conditions are highly separable, so the extra complexity of deep learning buys little accuracy here.
- **The CNN-vs-GRU accuracy gap is within seed noise.** Across six seeds the CNN averaged 32.5 errors (range 25–40) and the GRU 34.2 (range 20–40), about the same as Logistic Regression's 35. The headline run above is the CNN's best seed, so it should not be read as a typical result.
- **Detection delay tells a different story from accuracy.** Fault 4 is detected immediately by every model except the GRU, while Fault 2 is slowest for all models. Across seeds, the GRU tended to detect Faults 1 and 2 earlier than the CNN, and the CNN detected Fault 4 earlier.
- **Fault 2 is the hard case**, and its gradual signature is a plausible reason.

### Limitations

- Only 4 of the 21 TEP conditions are used, and the data are simulated.
- The same four test sequences are used both to compare models and to interpret errors, so the comparison is exploratory rather than a clean estimate of performance on new data.
- Detection delay depends on the "three correct predictions in a row" rule and, for the temporal models, on the window stride of 5.
- We have not tested whether *temporal* information is what helps the CNN and GRU; that would need a non-temporal baseline built on the same windows.

---

## Repository contents

| Path | What it is |
|---|---|
| `tep_fault_diagnosis_reorganised.ipynb` | The full analysis, to be read top to bottom |
| `figures/` | Figures produced by the notebook |
| `results/` | CSV tables produced by the notebook (sample-level metrics, window-level metrics, detection delay, seed sensitivity) |

## How to run

The notebook runs in Google Colab or locally. On first run it clones the dataset automatically. Requirements: `numpy`, `pandas`, `matplotlib`, `scikit-learn`, `torch`. The full notebook, including the six-seed experiment, takes a few minutes on a CPU.

## Data source

Downs, J. J., & Vogel, E. F. (1993). A plant-wide industrial process control problem. *Computers & Chemical Engineering*, 17(3), 245–255. Simulation data from the Braatz group database, mirrored at <https://github.com/believe563/tennessee-eastman-profBraatz-database>.
