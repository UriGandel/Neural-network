# Sleep Disorder Prediction: Tabular Classification with Keras

This repository contains a Deep Learning project focused on processing tabular health and lifestyle data to predict sleep disorders (Sleep Apnea, Insomnia, or None). The goal of this project is to demonstrate end-to-end data pipeline processing and the evaluation of multiple neural network architectures using TensorFlow and Keras.

##  Data Preprocessing Pipeline
Real-world datasets require significant cleaning before feeding them into a neural network. This project implements:
- **String Manipulation:** Splitting complex features like `Blood Pressure` (e.g., "120/80") into independent continuous variables (`Systolic pressure` and `Diastolic pressure`).
- **Encoding Categorical Data:** Applying `OneHotEncoder` for nominal variables (`Gender`, `Occupation`) to prevent false ordinal relationships, and `LabelEncoder` for ordinal features like `BMI Category`.
- **Target Mapping:** Converting string-based diagnoses into a numerical multiclass format for the output layer.

## Model Architectures Explored
To find the optimal fit, the script trains and compares three different `Sequential` models, increasing in complexity:
1. **Model 1 (Shallow):** A single hidden layer with 32 units (`ReLU`).
2. **Model 2 (Intermediate):** Two hidden layers with 64 and 32 units (`ReLU`).
3. **Model 3 (Deep):** Three hidden layers with 128, 64, and 32 units (`ReLU`).

All models use the `adam` optimizer and `sparse_categorical_crossentropy` to calculate the loss over a 3-node `softmax` output layer.

##  Tech Stack
- **Python 3**
- **Pandas:** For dataframe manipulation and data ingestion.
- **Scikit-Learn:** For categorical encoding and train/test splitting.
- **TensorFlow / Keras:** For building, compiling, and evaluating the neural networks.

