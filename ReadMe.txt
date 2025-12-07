5-Stage Pipeline Simulator with ML-Based Branch Prediction

This project simulates a 5-stage processor pipeline and uses a trained LSTM model to predict control flow branches (if, for) to optimize the instruction schedule.
It compares the total execution cycles of a baseline model against the LSTM-powered model to demonstrate cycle reduction.

Features:

Interactive Streamlit App: A web-based dashboard (app.py) to input custom pseudo-code.
Control Flow Graph (CFG): Automatically generates and visualizes the CFG for the input code.
Pipeline Simulation: Displays a cycle-by-cycle pipeline table showing instruction flow, stalls, and flushes.
ML vs. Baseline: Runs two simulations side-by-side: a baseline model and the trained LSTM model.
Performance Analysis: Includes a script (performance_plot.py) to benchmark the models and plot the results.

Prerequisites:

You will need Python 3.8+ and the following libraries:

TensorFlow
Pandas
NumPy
Streamlit
Matplotlib
NetworkX
scikit-learn
tqdm

Install all required libraries with the following command:

pip install tensorflow pandas numpy streamlit matplotlib networkx scikit-learn tqdm

How to Run:

Follow these steps in order to set up and run the project.

Step 1: Generate Training Data & Train Model
Before you can run the simulator, you must first generate the training data and then train the LSTM model.

1.1. Generate Training Data
Run training.py to generate random pseudo-code samples. This creates the data.csv file.

python training.py

1.2. Train the Model
Run train_model.py to read data.csv and train the model.
This will create the necessary model files (cfg_lstm_model.keras, cfg_lstm_tokenizer.pkl, cfg_lstm_meta.pkl).

# This will train for 30 epochs by default
python train_model.py

# You can specify a different number of epochs
python train_model.py --epochs 50


Step 2: Run the Main Simulator (Streamlit App)
With the model files created, you can now run the main interactive application.

streamlit run app.py (or) python -m streamlit run app.py

This will open a new tab in your browser.
You can write your own code or use the examples to see the CFG and pipeline simulations.

Step 3: Verify Model Performance (Generating the Plot)

To verify the performance difference between the baseline and LSTM models, run the performance_plot.py script. This script loads your trained model, generates 200 new code samples, runs both simulations, and plots the results.

python performance_plot.py

This will display the plot and save it as model_performance_vs_lines.png.

Project File Guide:

app.py: The main Streamlit web application.
performance_plot.py: Generates the performance comparison plot.
train_model.py: Trains the LSTM model using data.csv.
training.py: Generates the data.csv training data.
pipeline_simulator.py: Contains the 5-stage pipeline simulation logic.
instruction_scheduling_full_part_2.py: Predicts execution flow using the trained LSTM model.
random_code_generator.py: Generates random pseudo-code for training and plotting.
flow_inference_utils.py: Helper functions to load the trained model artifacts.
rule_based_flow.py: The simple "baseline" model simulator for comparison.
cfg_lstm_*.{keras,pkl}: The output files from the training process (model, tokenizer, metadata).