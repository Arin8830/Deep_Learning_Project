# Deep_Learning_Project

# Smart Human Activity Recognition Using Deep Learning

## 1. Introduction

Human Activity Recognition (HAR) is a technology that identifies human physical activities using sensor data.

In this project, we use smartphone sensor measurements collected from an accelerometer and gyroscope to recognize different human activities.

We implement and compare five deep learning architectures:

1. Artificial Neural Network (ANN)
2. Convolutional Neural Network (CNN)
3. Recurrent Neural Network (RNN)
4. Long Short-Term Memory (LSTM)
5. Bidirectional LSTM (BiLSTM)

The objective is to identify which deep learning architecture performs best for human activity classification.

## 2. Problem Statement

Identifying human physical activities manually can be difficult and time-consuming.

The objective is to develop an automated system that recognizes human activities using smartphone sensor data.

The system learns movement patterns from sensor measurements and classifies them into six activity categories.

## 3. Project Objectives

- Understand and process smartphone sensor data.
- Perform data cleaning and preprocessing.
- Prepare time-series data for deep learning.
- Implement five different deep learning architectures.
- Train and evaluate each model.
- Compare model performance.
- Identify the best-performing model.

## 4. Dataset Description

**Dataset:** UCI Human Activity Recognition Using Smartphones.

**Source:** UCI Machine Learning Repository.

https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones

### Dataset information

| Description | Value |
|---|---:|
| Total samples | 10,299 |
| Training samples | 7,352 |
| Testing samples | 2,947 |
| Time steps per sample | 128 |
| Sensor channels | 9 |
| Activity classes | 6 |

### Nine sensor signals

**Body acceleration:**
- body_acc_x
- body_acc_y
- body_acc_z

**Body gyroscope:**
- body_gyro_x
- body_gyro_y
- body_gyro_z

**Total acceleration:**
- total_acc_x
- total_acc_y
- total_acc_z

### Six activity classes

| Label | Activity |
|---:|---|
| 1 | WALKING |
| 2 | WALKING_UPSTAIRS |
| 3 | WALKING_DOWNSTAIRS |
| 4 | SITTING |
| 5 | STANDING |
| 6 | LAYING |

## 5. Technologies and Libraries Used

**Programming language:** Python

**Environment:** Kaggle Notebook

**Libraries:**
- NumPy – numerical operations.
- Pandas – data handling.
- Matplotlib – data visualization.
- Scikit-learn – preprocessing and evaluation.
- TensorFlow – deep learning implementation.
- Keras – neural network model development.

## 6. Data Preprocessing

Data preprocessing prepares raw sensor data for deep learning models.

### Step 1: Dataset loading

Loaded training and testing sensor data from the UCI HAR dataset.

### Step 2: Combining sensor signals

Combined nine inertial sensor signals into one three-dimensional array.

Training input shape:

`(7352, 128, 9)`

Testing input shape:

`(2947, 128, 9)`

Explanation:
- 7352: number of training samples.
- 128: time steps.
- 9: sensor features.

### Step 3: Missing value checking

Checked the dataset for missing values and invalid numerical values.

No missing or infinite values were found in the loaded sensor data.

### Step 4: Duplicate checking

Checked for duplicate training samples.

Result: 0 duplicate training samples.

### Step 5: Feature scaling

Used StandardScaler to normalize the sensor measurements.

Formula:

`z = (x - mean) / standard deviation`

The scaler was fitted using training data only and then applied to testing data.

### Step 6: Label encoding

Used LabelEncoder to convert activity labels into numerical classes.

Original labels:

`1, 2, 3, 4, 5, 6`

Encoded labels:

`0, 1, 2, 3, 4, 5`

### Step 7: Preparing ANN input

ANN requires flattened input.

ANN training shape:

`(7352, 1152)`

ANN testing shape:

`(2947, 1152)`

### Step 8: Preparing CNN, RNN, LSTM and BiLSTM input

These models use sequential data.

Training shape:

`(7352, 128, 9)`

Testing shape:

`(2947, 128, 9)`

## 7. Deep Learning Model Implementation

Five different deep learning architectures were implemented.

### 7.1 Artificial Neural Network (ANN)

ANN is a neural network consisting of interconnected layers that learn relationships between input features.

**Architecture:**

- Input layer: 1152 features.
- Dense layer: 256 neurons, ReLU.
- Dropout: 0.3.
- Dense layer: 128 neurons, ReLU.
- Dropout: 0.2.
- Dense layer: 64 neurons, ReLU.
- Output layer: 6 neurons, Softmax.

**Purpose:** Learn relationships between flattened sensor measurements and activity classes.

**Test accuracy: 90.57%**

### 7.2 Convolutional Neural Network (CNN)

CNN learns local patterns from sensor measurements using convolution operations.

For this project, Conv1D is used because the input contains sequential sensor data.

**Architecture:**

- Input: 128 time steps, 9 features.
- Conv1D: 64 filters, kernel size 3, ReLU.
- MaxPooling1D: pool size 2.
- Conv1D: 128 filters, kernel size 3, ReLU.
- MaxPooling1D: pool size 2.
- Flatten.
- Dense: 128 neurons, ReLU.
- Dropout: 0.3.
- Output: 6 neurons, Softmax.

**Purpose:** Extract local movement patterns from time-series sensor data.

**Test accuracy: 91.75%**

### 7.3 Recurrent Neural Network (RNN)

RNN is designed to process sequential data.

It uses information from previous time steps to learn temporal patterns.

**Architecture:**

- Input: 128 time steps, 9 features.
- SimpleRNN: 64 neurons, tanh.
- SimpleRNN: 32 neurons, tanh.
- Dense: 64 neurons, ReLU.
- Dropout: 0.3.
- Output: 6 neurons, Softmax.

**Purpose:** Learn sequential movement patterns from sensor measurements.

**Test accuracy: 88.29%**

### 7.4 Long Short-Term Memory (LSTM)

LSTM is an advanced type of RNN designed to learn long-term dependencies in sequential data.

It uses memory cells and gates to control information flow.

**Architecture:**

- Input: 128 time steps, 9 features.
- LSTM: 64 units, return_sequences=True.
- LSTM: 32 units.
- Dense: 64 neurons, ReLU.
- Dropout: 0.3.
- Output: 6 neurons, Softmax.

**Purpose:** Learn short-term and long-term movement patterns.

**Test accuracy: 91.04%**

### 7.5 Bidirectional LSTM (BiLSTM)

BiLSTM processes sequences in two directions:

- Forward direction.
- Backward direction.

This allows the model to learn information from both directions of the input sequence.

**Architecture:**

- Input: 128 time steps, 9 features.
- Bidirectional LSTM: 64 units, return_sequences=True.
- Bidirectional LSTM: 32 units.
- Dense: 64 neurons, ReLU.
- Dropout: 0.3.
- Output: 6 neurons, Softmax.

**Purpose:** Learn movement patterns using both forward and backward sequence information.

**Test accuracy: 90.36%**

## 8. Model Compilation and Training

All models used the following compilation configuration:

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Loss function | Sparse Categorical Crossentropy |
| Evaluation metric | Accuracy |
| Batch size | 32 |

Training used a validation split of 20% of the training data.

CNN and ANN were trained for 20 epochs, LSTM for 30 epochs, and RNN and BiLSTM also used EarlyStopping-based training.

EarlyStopping monitors validation loss and restores the best weights when configured with `restore_best_weights=True`.

## 9. Model Evaluation

The models were evaluated using the unseen test dataset.

The following evaluation metrics were considered:

### Accuracy

Measures the percentage of correctly classified samples.

### Precision

Measures how many predicted positive classifications are correct.

### Recall

Measures how many actual positive samples are correctly identified.

### F1-score

The harmonic mean of precision and recall.

### Confusion Matrix

Shows correct and incorrect predictions for each activity class.

## 10. Final Model Comparison

| Model | Test Accuracy |
|---|---:|
| ANN | 90.57% |
| CNN | **91.75%** |
| RNN | 88.29% |
| LSTM | 91.04% |
| BiLSTM | 90.36% |

### Best-performing model

CNN achieved the highest test accuracy of **91.75%**.

LSTM achieved 91.04%, while ANN achieved 90.57%.

The results show that CNN performed best among the five tested architectures on this dataset and experimental setup.

## 11. Observations

1. CNN achieved the highest test accuracy.
2. LSTM also performed well on sequential sensor data.
3. RNN achieved the lowest test accuracy among the five models.
4. BiLSTM did not outperform ordinary LSTM.
5. WALKING and LAYING were generally recognized with strong performance.
6. SITTING and STANDING were comparatively more difficult to distinguish.

## 12. Advantages

- Automatically recognizes human activities.
- Uses smartphone sensor data.
- Supports multiple deep learning architectures.
- Provides a comparison of different sequence-learning approaches.
- Can be useful in activity monitoring and human movement analysis.

## 13. Limitations

- The project recognizes only six predefined activities.
- Performance depends on the quality and characteristics of sensor data.
- SITTING and STANDING can be difficult to distinguish.
- The current project uses an existing labeled dataset.
- Real-time smartphone deployment has not been implemented.
- Fall detection is not included in the current classification classes.

## 14. Future Scope

The project can be extended by:

1. Implementing real-time activity recognition using smartphone sensors.
2. Developing a mobile application.
3. Exploring Transformer-based architectures.
4. Adding more activity categories.
5. Improving recognition of similar activities.
6. Exploring model optimization for mobile devices.
7. Extending the dataset and testing on different users.

## 15. Conclusion

In this project, we developed a Smart Human Activity Recognition system using smartphone accelerometer and gyroscope data.

Five deep learning architectures, ANN, CNN, RNN, LSTM and BiLSTM, were implemented and evaluated.

Among these models, CNN achieved the highest test accuracy of 91.75%, followed by LSTM with 91.04%.

The project demonstrates how deep learning techniques can recognize human activities from time-series sensor measurements.

It also provides a practical comparison of different neural network architectures for human activity classification.



These files contain the trained models and final performance comparison.

**Final outcome:** A five-model deep learning comparison system for classifying six human physical activities, with CNN achieving 91.75% test accuracy.
