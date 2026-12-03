
# Unsupervised Anomaly Detection in Software System Logs

A Comparative Analysis of Isolation Forest, Local Outlier Factor,
and One-Class SVM

## Project Information

- **Author:** Kanchan Thakur
- **Course:** SE 512 - Data Mining for Software Engineering
- **University:** St. Cloud State University
- **Semester:** Fall 2026
- **Programming Language:** Python
- **Development Environment:** GitHub Codespaces

## 1. Project Overview

Software systems continuously generate logs that contain valuable
information about system operations, failures, and unusual behavior.
Manually analyzing large volumes of logs is challenging, particularly
in distributed software environments.

This research compares three unsupervised anomaly detection
algorithms using the HDFS_v1 dataset:

- Isolation Forest
- Local Outlier Factor (LOF)
- One-Class Support Vector Machine (OCSVM)

The study investigates how feature normalization and training data
contamination influence anomaly detection performance and
computational efficiency.

## 2. Research Objectives

- Compare the detection performance of three anomaly detection
  algorithms.
- Investigate the impact of event-frequency normalization.
- Evaluate algorithm robustness under different training
  contamination levels.
- Compare model training and detection times.
- Examine detection performance on previously seen and unseen
  event patterns.

## 3. Dataset

This study uses the HDFS_v1 dataset provided by LogHub.

Dataset sources:

- https://github.com/logpai/loghub
- https://zenodo.org/records/8196385

### Dataset Characteristics

| Parameter | Value |
|---|---:|
| Total event occurrences | 11,175,629 |
| Total block sessions | 575,061 |
| Normal sessions | 558,223 |
| Anomalous sessions | 16,838 |
| Anomaly percentage | 2.928% |
| Original event features | 29 |
| Final event features | 28 |
| Unique event patterns | 589 |
| Conflicting feature patterns | 9 |

The dataset contains preprocessed HDFS event counts and
ground-truth labels associated with individual block sessions.

Ground-truth labels are used for controlled experimental sampling
and performance evaluation, but are not supplied to the models
during fitting.

## 4. Research Methodology

The experimental workflow consists of the following stages:

1. Dataset collection and verification.
2. Exploratory data analysis.
3. Data quality validation.
4. Feature preprocessing and normalization.
5. Controlled experimental sampling.
6. Anomaly detection model implementation.
7. Pilot experiments.
8. Full comparative experiments.
9. Statistical analysis and visualization.

Two feature representations are evaluated:

- Raw event occurrence counts.
- Normalized event frequencies.

The constant raw feature E22 is removed from both representations.
Normalization is calculated using the original total event count
of each session before E22 is removed.

## 5. Experimental Design

| Parameter | Configuration |
|---|---|
| Algorithms | Isolation Forest, LOF, One-Class SVM |
| Feature representations | Raw and normalized |
| Training contamination | 0%, 3%, and 5% |
| Training sample size | 10,000 |
| Validation sample size | 5,000 |
| Testing sample size | 20,000 |
| Random seeds | 42, 123, 2026 |
| Experimental configurations | 18 |
| Total experimental runs | 54 |

Training, validation, and testing sessions are separated using
unique session indices within each experimental split.

The same validation and testing samples are maintained across
algorithms, feature representations, and contamination scenarios
within each random seed.

A validation-based 97th-percentile anomaly score threshold is used
to provide a common nominal alert budget of 3%.

The actual alert percentage may differ because of tied scores.

## 6. Algorithm Configuration

| Algorithm | Parameters |
|---|---|
| Isolation Forest | 100 trees, maximum 256 samples per tree |
| Local Outlier Factor | 20 neighbors, Euclidean distance, novelty mode |
| One-Class SVM | RBF kernel, nu = 0.03, gamma = scale |

Model parameters remain fixed across experimental conditions.

## 7. Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Average precision
- False-positive rate
- False-negative rate
- Training time
- Detection time

The study emphasizes F1-score, recall, average precision,
and false-positive rate because of the highly imbalanced dataset.

## 8. Experimental Results

All 54 experimental runs were completed successfully.

### Mean F1-Score Across Three Random Seeds

| Algorithm | Features | 0% | 3% | 5% |
|---|---|---:|---:|---:|
| Isolation Forest | Raw | 0.1114 | 0.6493 | 0.6717 |
| Isolation Forest | Normalized | 0.1271 | 0.6346 | 0.5847 |
| LOF | Raw | 0.9458 | 0.3585 | 0.3403 |
| LOF | Normalized | 0.6894 | 0.3616 | 0.3266 |
| One-Class SVM | Raw | 0.6246 | 0.3501 | 0.4108 |
| One-Class SVM | Normalized | 0.5485 | 0.4678 | 0.2792 |

### Overall Performance Heatmap

![F1 Performance Heatmap](results/figures/f1_performance_heatmap.png)

### Impact of Training Contamination

![Raw Feature Results](results/figures/f1_contamination_raw.png)

![Normalized Feature Results](results/figures/f1_contamination_normalized.png)

### Computational Efficiency

| Algorithm | Mean Training Time | Mean Detection Time |
|---|---:|---:|
| Isolation Forest | 0.1741 s | 0.0592 s |
| Local Outlier Factor | 0.4668 s | 0.9548 s |
| One-Class SVM | 0.2364 s | 0.3474 s |

![Computational Efficiency](results/figures/computational_efficiency.png)

## 9. Key Findings

- LOF achieved the highest mean F1-score of 0.9458 when
  trained on clean data using raw event counts.

- Isolation Forest outperformed the other algorithms under
  the evaluated 3% and 5% training contamination conditions.

- LOF experienced substantial performance degradation when
  anomalous sessions were introduced into the training data.

- Feature normalization did not consistently improve
  anomaly detection performance.

- Isolation Forest demonstrated the lowest computational
  cost among the evaluated algorithms.

- Repeated event patterns substantially influenced the
  interpretation of detection performance.

- No single algorithm achieved the strongest performance
  under every experimental condition.

## 10. Research Limitations

- The experiments use one software system log dataset.
- The dataset contains highly repetitive event-count patterns.
- Some identical feature patterns have conflicting class labels.
- Training and testing datasets share many feature patterns,
  despite having distinct session identifiers.
- Event-count representations do not preserve event order
  or temporal dependencies.
- Fixed hyperparameters are used instead of extensive tuning.
- Results are based on three random seeds and are interpreted
  using descriptive statistics.
- Findings represent an internal benchmark rather than
  independent external validation.

## 11. Project Structure

    Log-Anomaly-Detection/
    |
    |-- data/
    |   |-- raw/
    |   |-- processed/
    |
    |-- src/
    |   |-- exploratory_analysis.py
    |   |-- preprocessing.py
    |   |-- experimental_sampling.py
    |   |-- models.py
    |   |-- evaluation.py
    |   |-- run_experiments.py
    |   |-- analyze_results.py
    |
    |-- results/
    |   |-- figures/
    |   |-- metrics/
    |
    |-- logs/
    |-- .gitignore
    |-- requirements.txt
    |-- README.md

The raw dataset, processed datasets, virtual environment,
and execution logs are excluded from version control.

## 12. Installation and Setup

Clone the repository:

    git clone https://github.com/kanchan-thakur5420/Log-Anomaly-Detection.git

Navigate to the project:

    cd Log-Anomaly-Detection

Create and activate a Python virtual environment:

    python -m venv .venv
    source .venv/bin/activate

Install the required libraries:

    pip install -r requirements.txt

Create the required directories:

    mkdir -p data/raw data/processed logs
    mkdir -p results/metrics results/figures

## 13. Dataset Download

Download the HDFS_v1 dataset:

    wget -O data/raw/HDFS_v1.zip "https://zenodo.org/records/8196385/files/HDFS_v1.zip?download=1"

Verify the downloaded archive:

    md5sum data/raw/HDFS_v1.zip

Expected MD5 checksum:

    76a24b4d9a6164d543fb275f89773260

Extract the dataset:

    unzip data/raw/HDFS_v1.zip -d data/raw/

## 14. Reproducing the Experiments

Execute the scripts in the following order.

### Exploratory Data Analysis

    python src/exploratory_analysis.py

### Data Preprocessing

    python src/preprocessing.py

### Experimental Sampling

    python src/experimental_sampling.py

### Pilot Experiment

    python src/run_experiments.py --pilot

### Full Comparative Experiments

    python src/run_experiments.py

### Statistical Analysis and Visualization

    python src/analyze_results.py

The generated experimental results and figures are saved
in the results directory.

## 15. Research Environment

| Component | Configuration |
|---|---|
| Development environment | GitHub Codespaces |
| Operating system | Linux |
| Python version | 3.14.2 |
| CPU cores | 2 |
| Total RAM | Approximately 7.8 GiB |
| Main libraries | NumPy, pandas, scikit-learn, Matplotlib |

## 16. Dataset Acknowledgments

The HDFS_v1 dataset is provided by the LogHub project.

The dataset documentation identifies the following publications:

1. Wei Xu, Ling Huang, Armando Fox, David Patterson,
   and Michael Jordan. Detecting Large-Scale System Problems
   by Mining Console Logs. ACM SOSP, 2009.

2. Jieming Zhu, Shilin He, Pinjia He, Jinyang Liu,
   and Michael R. Lyu. Loghub: A Large Collection of
   System Log Datasets for AI-driven Log Analytics.
   IEEE ISSRE, 2023.

## 17. Conclusion

This research demonstrates that anomaly detection performance
depends on training data quality, feature representation,
and algorithm characteristics.

LOF demonstrates strong detection performance under clean
training conditions, while Isolation Forest provides stronger
performance under the evaluated contaminated training conditions
and lower computational cost.

The findings highlight the importance of evaluating anomaly
detection algorithms under multiple realistic experimental
conditions rather than relying on a single performance metric
or experimental configuration.
