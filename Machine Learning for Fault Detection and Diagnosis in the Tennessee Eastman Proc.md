# Machine Learning for Fault Detection and Diagnosis in the Tennessee Eastman Process

Yoonjun Kim · Revised December 2026

## Abstract

Reliable fault detection and diagnosis is important for complex chemical processes, where a fault may appear as an evolving pattern across many variables. This study compares four machine learning models for classifying the operating condition of the simulated Tennessee Eastman Process (TEP) as Normal, Fault 1, Fault 2 or Fault 4: Logistic Regression and Random Forest, which classify single samples, and a one-dimensional convolutional neural network (1D CNN) and a gated recurrent unit (GRU) network, which classify windows of 50 consecutive samples. Models are fitted and validated on training sequences only and are then evaluated together on separate test sequences in which each fault begins after 160 normal samples. Evaluation uses accuracy, macro-averaged F1-score, confusion matrices, false alarms and detection delay. In a single run, sample-level test accuracy ranges from 97.89% (Random Forest) to 99.35% (CNN), with Logistic Regression at 99.09%. Retraining the neural networks with six random seeds shows that the CNN and GRU differ by less than their own run-to-run spread (mean 32.5 versus 34.2 errors out of 3,840), so their accuracy ranking should not be trusted. Detection delay, in contrast, shows consistent patterns: Fault 2 is the slowest fault to detect for every model, the GRU detects Faults 1 and 2 earlier than the CNN, and the CNN detects Fault 4 earlier than the GRU. These findings suggest that fault diagnosis models should be judged by how they behave at fault onset as well as by overall accuracy, and that conclusions about neural architectures require repeated training runs.

## 1. Introduction

### 1.1 Background and motivation

Modern chemical plants are multivariable, closed-loop systems in which a disturbance in one place propagates through the process, and even a small fault can lead to severe degradation overall (Muhammad et al., 2021). Timely and reliable identification of faults is therefore essential. Machine learning is an attractive approach because it can learn the signature of each operating condition directly from process data.

The Tennessee Eastman Process (Downs & Vogel, 1993) is a widely used benchmark for machine-learning-based Fault Detection and Diagnosis (FDD) (Golyadkin et al., n.d.). It is a simulated plant with 52 recorded variables and 21 programmed faults, which makes it possible to study different operating conditions systematically.

### 1.2 Research questions

This study considers four operating conditions of the TEP (Normal, Fault 1, Fault 2 and Fault 4) and asks:

1. How well do simple sample-wise classifiers (Logistic Regression and Random Forest) separate the four conditions?
2. Which process variables carry the signal for each fault, and how do those signals evolve after a fault begins?
3. Do models that read a window of consecutive samples (a 1D CNN and a GRU) improve on the sample-wise baselines, both in accuracy and in how quickly a fault is recognised after it begins?
4. How much of any difference between models is real, and how much is run-to-run variation caused by random initialisation?

### 1.3 Approach and structure

We first build two classical baselines and use them to identify informative process variables. We then build window-based temporal models, and compare all four models under one evaluation protocol that includes a fault-specific detection delay in addition to the usual classification metrics. Finally, we retrain the neural networks with several random seeds to check how stable the conclusions are.

Section 2 describes the data and the classification problem. Section 3 describes the methods and the evaluation protocol. Section 4 presents the results, Section 5 discusses them together with the limitations of the study, and Section 6 concludes and suggests future work. All results in this report are produced by the accompanying Jupyter notebook, which also generates the figures referred to below.

## 2. Data and Problem Formulation

### 2.1 The TEP dataset

The data come from the Tennessee Eastman Process simulation database provided by the University of Illinois (see References). Each observation is a simulated process measurement taken every 3 minutes and contains 52 variables: 41 measured variables (xmeas\_1 to xmeas\_41) and 11 manipulated variables (xmv\_1 to xmv\_11).

This study is restricted to four classes: Normal operation and Faults 1, 2 and 4. It does not attempt to diagnose all 21 faults of the full benchmark. The classes are encoded 0, 1, 2 and 4; these numbers identify the classes and do not imply an order. According to the standard description of the process (Downs & Vogel, 1993), the three faults are all step changes in a process disturbance:

| Fault | Disturbance |
| --- | --- |
| 1 | Step change in the A/C feed ratio (stream 4) |
| 2 | Step change in the B composition (stream 4) |
| 4 | Step change in the reactor cooling water inlet temperature |

### 2.2 Training, validation and test data

Each class has one training sequence and one test sequence. Every sample in a training sequence takes the label of its file. The 480-sample fault training sequences are therefore labelled as faulty throughout, and the 500-sample Normal sequence as normal.

Each training sequence is split chronologically: the first 80% is used for fitting and the last 20% for validation. The split is chronological because neighbouring process samples are strongly correlated; a random split would place near-duplicate samples on both sides and make validation scores optimistic.

The test sequences contain 960 samples each. By the TEP convention, the first 160 samples of each fault test sequence are normal and the fault begins at sample index 160 (zero-based) (Zhang et al., 2021). The test data therefore preserve the transition from normal to faulty operation, which allows prediction behaviour at the onset to be evaluated.

| Class | Training sequence | Fitting | Validation | Test samples |
| --- | --- | --- | --- | --- |
| Normal | 500 | 400 | 100 | 1,440 |
| Fault 1 | 480 | 384 | 96 | 800 |
| Fault 2 | 480 | 384 | 96 | 800 |
| Fault 4 | 480 | 384 | 96 | 800 |
| Total | 1,940 | 1,552 | 388 | 3,840 |

The 1,440 normal test samples are the 960 samples of the Normal sequence plus the 480 pre-onset samples of the three fault sequences.

## 3. Methodology

### 3.1 Evaluation protocol

The protocol is designed to keep information from the test sequences out of model building:

- The chronological fitting/validation split is made before any modelling and is shared by every model.
- All scalers and models are fitted on the fitting portion only. Validation data are used to monitor training, never to update weights.
- The test sequences are scored for all four models in one place (Section 4.3 onwards). Later analysis of the test sequences (Section 5) is descriptive and does not change any model.

The test sequences are nevertheless used both to compare models and to interpret errors, so the comparison remains exploratory (see Section 5.5).

### 3.2 Classical baselines

Two sample-wise classifiers, each treating a single 52-variable observation independently, provide reference points.

- **Logistic Regression** estimates class probabilities from a weighted combination of the features. Features are standardised first, and the classifier uses at most 2,000 iterations and a fixed random seed.
- **Random Forest** is an ensemble of decision trees that can capture nonlinear relationships and interactions. It uses 200 trees and a fixed random seed, with the other settings at their library defaults (including a minimum of one sample per leaf).

### 3.3 Analysis of process variables

Using the training sequences only, three complementary views identify which variables distinguish the classes:

- **Random Forest feature importance** shows which variables the fitted forest relies on.
- **Standardised mean difference (SMD)** compares each fault with Normal for all 52 variables: SMD = (mean of fault − mean of Normal) / pooled standard deviation, where the pooled standard deviation is the square root of the average of the two class variances.
- **Time-series plots** of the leading variables show how each signature evolves.

These are descriptive and predictive associations, not evidence that a variable causes a fault.

### 3.4 Windowing

The temporal models receive a window of 50 consecutive samples with 52 variables each (a 50 × 52 array), taken every 5 samples, so consecutive windows overlap. Three design choices prevent leakage: the fitting/validation split is made before windowing, so no window crosses the boundary; the standardisation scaler is fitted on the fitting portion only; and test data are scaled with those same statistics.

Training and validation windows take the label of their sequence. Test windows take the majority label of the samples they contain; a tie, which occurs only at the onset, is assigned to the lower class index (Normal). This gives 272 fitting windows, 41 validation windows and 732 test windows (267 Normal and 155 for each fault).

### 3.5 One-dimensional convolutional neural network

A 1D CNN slides convolutional filters along the time axis, so it learns local temporal patterns across all variables at once. The network used here has one convolutional layer (52 input channels, 32 filters, kernel size 5), a ReLU activation, max pooling of size 2, and a linear layer from the 800 pooled features to four class scores. It has 11,556 trainable parameters.

### 3.6 Gated recurrent unit network

A GRU is a recurrent network that reads a sequence step by step and uses an update gate and a reset gate to control how much past information is kept or discarded. The network used here has one GRU layer with a hidden dimension of 32, followed by a linear layer that maps the final hidden state to four class scores. It has 8,388 trainable parameters.

### 3.7 Training procedure and random seeds

Both networks are trained with the same settings: Adam optimiser with a learning rate of 0.001, cross-entropy loss, batch size 32 and 50 epochs. The model after the final epoch is used (no early stopping or checkpoint selection), and no hyperparameter search was performed. Both networks receive identical input tensors.

The random seed is reset immediately before each network is created. The main results use seed 42. To measure run-to-run variation, both networks are retrained under the same procedure with seeds 42, 0, 1, 2, 3 and 4.

### 3.8 Evaluation metrics

**Classification metrics.** Accuracy, macro-averaged precision, recall and F1-score, the number of errors, and confusion matrices. Macro-averaging gives each class equal weight.

**Window level and sample level.** Because consecutive windows overlap, each sample is covered by up to 10 windows. We therefore evaluate the temporal models at two levels. Window-level metrics measure how accurately each window is classified. For sample-level metrics, the windows covering a sample vote and the majority class becomes that sample’s prediction, giving one prediction per sample that is directly comparable with the sample-wise baselines. Every test sample is covered by at least one window.

**Detection delay.** For a fault with onset index 160, the detection delay is the number of samples from the onset to the first index at which three consecutive predictions all equal the true fault class. A delay is reported in samples (one sample is 3 minutes of process time). This rule is a design choice, and a different persistence requirement would give different delays.

**False alarms.** The number of Normal test samples that are predicted as a fault, counted over all 1,440 Normal samples and, separately, over the 480 pre-onset samples of the fault sequences.

## 4. Results

### 4.1 Validation performance

On the validation split, all four models classify every sample (Logistic Regression and Random Forest, 388 samples) or every window (CNN and GRU, 41 windows) correctly. The CNN and GRU reach 100% validation accuracy within 10 epochs. Validation therefore cannot discriminate between the models: the validation portions come from the same sequences as the fitting portions, where the fault is already fully established. The comparison in the rest of this section uses the test sequences.

### 4.2 Process variables that distinguish the classes

Random Forest importance identifies xmv\_10 as by far the most important variable (0.256), followed by xmeas\_1 (0.072), xmv\_6 (0.070), xmv\_3 (0.065) and xmeas\_18 (0.058). The SMD analysis over all 52 variables agrees with this ranking and gives a variable-by-variable picture for each fault:

| Fault | Variable | SMD vs Normal | RF importance |
| --- | --- | --- | --- |
| 1 | xmv\_3 | +5.59 | 0.065 |
| 1 | xmeas\_1 | +5.58 | 0.072 |
| 2 | xmeas\_10 | +5.26 | 0.050 |
| 2 | xmv\_6 | +5.22 | 0.070 |
| 4 | xmv\_10 | +7.48 | 0.256 |

Fault 1 and Fault 2 each have two variables with very large SMD, and the next largest values are much smaller (xmeas\_4 at −2.72 for Fault 1 and xmeas\_22 at +3.33 for Fault 2). The two Fault 1 variables have nearly identical SMD, which suggests they carry largely redundant information; the same holds for the two Fault 2 variables. Fault 4 is characterised by a single variable: after xmv\_10, no variable has an absolute SMD above 0.41. This single-variable signature is consistent with xmv\_10 receiving the largest share of Random Forest importance.

&#91;Insert Figure 1: figures/training\_timeseries.png — the candidate variables across the four training sequences.\]

**Figure 1.** Candidate variables across the training sequences. Some signatures appear as a sudden level shift, while others develop gradually.

&#91;Insert Figure 2: figures/rf\_feature\_importance.png — Random Forest importance of the top 15 variables.\]

**Figure 2.** Top 15 variables by Random Forest importance.

### 4.3 Test performance at the sample level

Table 1 compares all four models on the same 3,840 test samples (main run, seed 42).

| Model | Accuracy | Macro F1 | Errors |
| --- | --- | --- | --- |
| Logistic Regression | 99.09% | 99.15% | 35 |
| Random Forest | 97.89% | 98.06% | 81 |
| 1D CNN | 99.35% | 99.39% | 25 |
| GRU | 98.96% | 99.02% | 40 |

**Table 1.** Sample-level test performance. The CNN and GRU rows are obtained by majority voting over overlapping windows.

All four models exceed 97.8% accuracy. Logistic Regression outperforms Random Forest, and in this run the CNN has the fewest errors. Section 4.7 shows that the CNN-versus-GRU ordering is not stable across seeds.

### 4.4 Structure of the errors

| Model | Normal (of 1,440) | Fault 1 (of 800) | Fault 2 (of 800) | Fault 4 (of 800) |
| --- | --- | --- | --- | --- |
| Logistic Regression | 15 | 4 | 16 | 0 |
| Random Forest | 67 | 2 | 12 | 0 |
| 1D CNN | 0 | 5 | 20 | 0 |
| GRU | 0 | 0 | 15 | 25 |

**Table 2.** Number of misclassified samples by true class.

Three patterns stand out.

- **No model confuses one fault with another.** Every error on a fault sample is a fault predicted as Normal.
- **The sample-wise baselines raise false alarms on Normal data; the temporal models did not.** Random Forest misclassifies 67 Normal samples as Fault 2 (66 of them in the Normal test sequence), and Logistic Regression misclassifies 15 (14 as Fault 2 and 1 as Fault 1). The CNN and GRU make no Normal errors in the main run. This is the main reason Random Forest ranks last in Table 1: it actually makes the fewest errors on fault samples (14 out of 2,400 post-onset fault samples, against 20 for Logistic Regression, 25 for the CNN and 40 for the GRU). The absence of Normal errors for the temporal models is shown for seed 42 only, since Normal errors were not recorded per seed.
- **Errors on fault samples occur right after the onset.** For the CNN, the errors on Fault 1 are samples 160–164 and on Fault 2 are samples 160–179, in each case an unbroken run starting at the onset. The GRU’s errors on Fault 4 are samples 160–184. For Fault 2, all four models make all of their errors within the first 100 samples after the onset (samples 160–259) and none afterwards.

&#91;Insert Figure 3: figures/confusion\_matrices\_sample\_level.png — confusion matrices of the four models.\]

**Figure 3.** Sample-level confusion matrices on the test sequences.

### 4.5 Window-level performance

At the window level on the 732 test windows, the CNN reaches 99.45% accuracy and 99.49% macro F1 (4 errors), and the GRU reaches 99.04% accuracy and 99.11% macro F1 (7 errors). These numbers describe overlapping, majority-labelled windows and are not directly comparable with the sample-level numbers in Table 1.

### 4.6 Detection delay and false alarms

| Model | Fault 1 delay | Fault 2 delay | Fault 4 delay | Normal samples misclassified |
| --- | --- | --- | --- | --- |
| Logistic Regression | 6 | 15 | 0 | 15 |
| Random Forest | 2 | 12 | 0 | 67 |
| 1D CNN | 5 | 20 | 0 | 0 |
| GRU | 0 | 15 | 25 | 0 |

**Table 3.** Detection delay in samples (one sample = 3 minutes), using three consecutive correct predictions, and the number of the 1,440 Normal test samples that are misclassified. Over the 480 pre-onset samples of the fault sequences, the false alarms are 2 (Logistic Regression), 1 (Random Forest) and 0 (CNN and GRU).

The delays differ markedly between faults. Fault 4 is detected immediately by three of the four models, whereas Fault 2 has the longest delay for the CNN, Logistic Regression and Random Forest, and the GRU’s longest delay occurs for Fault 4 (25 samples, i.e. 75 minutes). Delays of the CNN and GRU are multiples of 5 because the window stride is 5, whereas the baselines can resolve single samples.

&#91;Insert Figure 4: figures/onset\_predictions.png — predictions of all four models around the fault onset.\]

**Figure 4.** Predictions of the four models around the fault onset (samples 130–260) for each fault sequence.

### 4.7 Sensitivity to the random seed

Table 4 summarises six training runs per network (seeds 42, 0, 1, 2, 3, 4). The per-seed results are given in Appendix B.

| Model | Mean errors | Range of errors | Mean accuracy (SD) | Fault 1 delay | Fault 2 delay | Fault 4 delay |
| --- | --- | --- | --- | --- | --- | --- |
| 1D CNN | 32.5 | 25–40 | 99.15% (0.14 pp) | 5–10 | 20–25 | 0 |
| GRU | 34.2 | 20–40 | 99.11% (0.19 pp) | 0 | 10–15 | 5–25 |

**Table 4.** Variation across six seeds. Delays are given as the minimum–maximum over seeds, in samples. pp = percentage points.

The main-run CNN (25 errors) is its best seed, and the GRU’s best seed has fewer errors still (20). The CNN and GRU accuracy distributions overlap almost completely, and Logistic Regression’s 35 errors lies inside the range of both. In contrast, the delay pattern is consistent across seeds: the GRU detects Fault 1 immediately in all six runs while the CNN needs 5–10 samples; the GRU detects Fault 2 sooner (10–15 versus 20–25 samples); and the CNN detects Fault 4 immediately in all six runs, while the GRU needs 5–25 samples.

## 5. Discussion

### 5.1 Simple models are strong baselines

Across six seeds the CNN averages 99.15% accuracy, which is about the same as Logistic Regression’s 99.09%. The faults considered here cause large, persistent shifts in a handful of variables (SMD above 5 for the two leading variables of Faults 1 and 2, and 7.5 for Fault 4), which even a linear decision boundary can exploit. In this setting, the added complexity of deep temporal models brings no clear gain in accuracy. Model complexity alone does not guarantee better performance: Random Forest ranks last on accuracy, not because it misses faults but because of its false alarms on Normal data.

### 5.2 Accuracy and detection speed measure different things

Because each fault sequence contains 640 samples after the onset period during which all models are almost always correct, overall accuracy is dominated by the steady state. The differences between models (a few tens of samples out of 3,840) arise almost entirely in the first samples after the onset and from false alarms. Detection delay and false-alarm counts look at exactly these moments and give a different picture from accuracy alone. For example, the CNN and GRU have similar accuracy, yet they differ systematically in which faults they detect first. Fault diagnosis should therefore be evaluated both by how accurately a model classifies observations and by how its predictions behave as the process moves from normal to faulty operation.

The voting step in the temporal models also appears to suppress isolated false alarms: the CNN and GRU had no Normal errors in the main run, whereas the two sample-wise models had 15 and 67. Confirming that this is an effect of aggregating windows, rather than of the models themselves, would require applying the same voting to the baselines.

### 5.3 Why Fault 2 is hardest

Fault 2 has the longest delay for three of the four models, and its delays remain at 10 samples or more for the temporal models in all seeds. The test sequences suggest a reason. After the onset, the leading Fault 2 variables do not jump; they ramp. In the Fault 2 test sequence, xmv\_6 has a mean of about 40 before the onset (standard deviation 1.4) and is still at 37.6–40.3 during the first 10 samples after the onset, i.e. inside its normal range. It then rises steadily, reaching about 68 by sample 200 and settling near 83. The behaviour of xmeas\_10 is similar: it rises from about 0.34 to about 0.70 over the same period. A model therefore has little to distinguish Fault 2 from normal operation until the variables have moved far enough, which is consistent with the delays of 12–20 samples.

Fault 4 shows the opposite behaviour. The single leading variable xmv\_10 changes from a mean of about 41 before the onset to 47.3 at the onset sample itself and then settles near 45, a jump of more than 10 pre-onset standard deviations, and indeed three of the four models detect Fault 4 with no delay.

A process-engineering reading of this contrast is plausible but was not tested here. According to the variable listing of Downs and Vogel (1993), xmv\_6 and xmeas\_10 belong to the purge of the gas recycle loop, so a feed-composition disturbance (Fault 2) reaches them only after propagating through the closed-loop process and the control system’s compensation, producing a gradual response. By contrast, xmv\_10 is the reactor cooling water flow, which the temperature control loop adjusts immediately when the cooling water inlet temperature (Fault 4) steps. Checking these explanations against the process flowsheet and control structure is left to future work.

### 5.4 CNN versus GRU

The two networks cannot be separated on accuracy: their six-seed distributions overlap almost entirely (Table 4). A single run is therefore a poor basis for choosing between them; the main-run CNN result happens to be the best of six, and the original ordering would have reversed had a different seed been chosen.

The delay differences, however, are consistent across all six seeds. The GRU detects Faults 1 and 2 earlier, and the CNN detects Fault 4 earlier. These experiments do not isolate the cause. Possible factors include how a recurrent hidden state accumulates evidence over the window compared with how a single convolutional layer with pooling weights its positions, but testing them would need dedicated ablations.

### 5.5 Limitations

- **Scope.** Only four of the 21 TEP conditions are used, and the data are simulated. Easy-to-separate faults may overstate the achievable performance.
- **One test sequence per class.** Results describe these particular sequences. The same test sequences are used to compare models and to interpret errors, so the comparison is exploratory and not an untouched estimate of deployment performance.
- **Non-causal voting.** A sample’s vote includes windows that extend up to 49 samples into its future, which would not be available in real-time monitoring. As a result, the reported delays of the CNN and GRU may be shorter than an online system could achieve. For example, the CNN’s sustained detection of Fault 1 occurs 5 samples after the onset, before xmv\_3 and xmeas\_1 visibly rise (between samples 165 and 170). A causal evaluation, where each prediction uses only the window ending at the current sample, is needed to measure real-time behaviour.
- **Delay definition.** Delay depends on the three-consecutive-predictions rule, and for the temporal models it is quantised by the window stride and influenced by the 50-sample window.
- **No tuning and no non-temporal control.** Architectures and hyperparameters were fixed in advance, so the comparison is between specific configurations and not between tuned versions of each family. This study also did not test whether temporal information is responsible for the neural networks’ performance, because there is no non-temporal model on the same windows.
- **Seeds.** Seed variation was measured for the neural networks only, and only six seeds were used.

## 6. Conclusion and Future Work

This study compared Logistic Regression, Random Forest, a 1D CNN and a GRU for diagnosing Normal operation and Faults 1, 2 and 4 of the Tennessee Eastman Process, using a single protocol with leakage controls and with sample-level, window-level, false-alarm and detection-delay metrics.

The main conclusions are:

1. **The classical baselines are strong.** Logistic Regression reaches 99.09% sample-level test accuracy, and the CNN’s average over six seeds (99.15%) is essentially the same. Random Forest ranks last on accuracy because of false alarms on Normal data, although it makes the fewest errors on fault samples.
2. **The CNN-versus-GRU accuracy ranking is not reliable.** Across seeds, their error counts overlap (CNN 25–40, GRU 20–40), so conclusions about architectures should be based on repeated runs.
3. **Detection delay reveals consistent differences that accuracy hides.** Fault 2 is slowest for all models, the GRU is faster on Faults 1 and 2, and the CNN is faster on Fault 4.
4. **Fault 2 is hard because its signature develops gradually.** Its leading variables stay within their normal range for about the first 10 samples and then ramp for more than 40 samples, whereas Fault 4 produces an immediate jump in xmv\_10.

The findings apply to the selected fault classes, simulated data and the experimental protocol described above.

Future work could proceed in several directions:

- **Causal evaluation.** Evaluate each prediction using only the window ending at the current sample, to measure real-time detection delay and false-alarm behaviour.
- **A non-temporal control.** Train classical models on the same windows (for example, flattened or summarised windows) to test whether temporal information is what helps the neural networks.
- **Stronger statistics.** Repeat the classical models over several seeds, use additional simulation runs and reserve test sequences exclusively for final evaluation.
- **Sensitivity of the delay metric.** Study how delay changes with the persistence rule and with the window stride.
- **More fault classes.** Extend to further TEP faults, including those that are known to be hard to detect, and evaluate false alarms and missed detections more fully.
- **Process interpretation.** Test the proposed explanations of the Fault 2 and Fault 4 signatures against the TEP flowsheet and control structure.

## References

Database used: https://github.com/believe563/tennessee-eastman-profBraatz-database

Downs, J. J., & Vogel, E. F. (1993). A plant-wide industrial process control problem. Computers & Chemical Engineering, 17(3), 245–255.

Golyadkin, M., Shtark, M., Ivanov, P., Kozhevnikov, A., Zhukov, L., Makarov, I., & Airi. (n.d.). Plug-and-play unsupervised fault detection and diagnosis for complex industrial monitoring. Retrieved November 6, 2026, from https://ijcai.org/proceedings/2024/1005.pdf

Muhammad, N., Shah, M. A., Zabiri, H., Ammar, T. S. A., & Alamin, I. (2021). Improved process monitoring using the CUSUM and EWMA-based multiscale PCA fault detection framework. Chinese Journal of Chemical Engineering, 29, 253–265. https://doi.org/10.1016/j.cjche.2020.08.035

Zhang, J., Luo, W., & Dai, Y. (2021). Integrated Diagnostic Framework for process and sensor faults in chemical industry. Sensors (Basel, Switzerland), 21(3), 822. https://doi.org/10.3390/s21030822

## Appendix A. Experimental settings

| Item | Setting |
| --- | --- |
| Fitting / validation split | First 80% / last 20% of each training sequence |
| Window size / stride | 50 samples / 5 samples |
| Scaling | Standardisation fitted on the fitting portion |
| Logistic Regression | Standardisation + classifier, max 2,000 iterations, seed 42 |
| Random Forest | 200 trees, library defaults otherwise, seed 42 |
| 1D CNN | Conv1d(52→32, kernel 5, padding 2), ReLU, MaxPool(2), Linear(800→4); 11,556 parameters |
| GRU | 1 layer, hidden size 32, Linear(32→4); 8,388 parameters |
| Optimisation (CNN and GRU) | Adam, learning rate 0.001, cross-entropy loss, batch size 32, 50 epochs |
| Detection rule | 3 consecutive correct predictions after onset index 160 |

## Appendix B. Results for each seed

| Model | Seed | Errors | Accuracy | Fault 1 delay | Fault 2 delay | Fault 4 delay |
| --- | --- | --- | --- | --- | --- | --- |
| 1D CNN | 42 | 25 | 99.35% | 5 | 20 | 0 |
| 1D CNN | 0 | 40 | 98.96% | 10 | 25 | 0 |
| 1D CNN | 1 | 30 | 99.22% | 10 | 20 | 0 |
| 1D CNN | 2 | 35 | 99.09% | 10 | 25 | 0 |
| 1D CNN | 3 | 35 | 99.09% | 10 | 25 | 0 |
| 1D CNN | 4 | 30 | 99.22% | 10 | 20 | 0 |
| GRU | 42 | 40 | 98.96% | 0 | 15 | 25 |
| GRU | 0 | 35 | 99.09% | 0 | 10 | 20 |
| GRU | 1 | 35 | 99.09% | 0 | 10 | 20 |
| GRU | 2 | 35 | 99.09% | 0 | 10 | 20 |
| GRU | 3 | 40 | 98.96% | 0 | 10 | 25 |
| GRU | 4 | 20 | 99.48% | 0 | 10 | 5 |
