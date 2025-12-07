import os
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import warnings
from tqdm import tqdm # Optional, for a nice progress bar

# Suppress TensorFlow and UserWarnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# --- Import functions from your project files ---
try:
    from flow_inference_utils import load_artifacts
    from random_code_generator import generate_code_snippet
    from rule_based_flow import simulate_rule_based_flow
    from instruction_scheduling_full_part_2 import predict_flow_for_code
    from pipeline_simulator import simulate_pipeline_table
except ImportError as e:
    print(f"Error: Could not import necessary project files. Make sure all .py files are in the same directory.")
    print(f"Details: {e}")
    exit()

def generate_simulation_data(model, tokenizer, meta, num_samples=100, flush_penalty=2):
    """
    Generates random code snippets and simulates both rule-based and LSTM
    models to gather performance data.

    Args:
        model: The loaded Keras model.
        tokenizer: The loaded tokenizer.
        meta: The loaded metadata dictionary.
        num_samples (int): Number of random code snippets to generate.
        flush_penalty (int): The penalty for misprediction, passed to the simulator.

    Returns:
        pd.DataFrame: A DataFrame with columns ['num_lines', 'cycles_rule', 'cycles_lstm'].
    """
    print(f"Generating and simulating {num_samples} code snippets...")
    results = []

    # Use tqdm for a progress bar if available
    for _ in tqdm(range(num_samples), desc="Simulating"):
        try:
            # 1. Generate a new code snippet
            # full_code is like "a=1\nif(a>0){...}\nEND"
            full_code, _ = generate_code_snippet()

            # Clean up the code to match app.py's logic (remove trailing END)
            lines = full_code.split('\n')
            if lines and lines[-1].strip() == "END":
                lines = lines[:-1]
            
            code_input = "\n".join(lines)
            
            # 2. Get the number of lines (our X-axis)
            # We use the line count of the *input* code
            num_lines = len(code_input.split('\n'))

            # 3. Run Rule-Based (Baseline) Simulation
            rule_path, _ = simulate_rule_based_flow(code_input)
            rule_instructions = [n[1] for n in rule_path]
            
            # Extract ground truth branch decisions
            truth = {}
            for i, n in enumerate(rule_path):
                if "if(" in n[1] or "for(" in n[1]:
                    truth[i] = n[2] # n[2] is 'ENTER' or 'SKIP'

            # 4. Run LSTM-Based Simulation
            lstm_path = predict_flow_for_code(code_input, model, tokenizer, meta)
            lstm_instructions = [n[1] for n in lstm_path]

            # Extract LSTM predicted branch decisions
            pred = {}
            for i, n in enumerate(lstm_path):
                 if "if(" in n[1] or "for(" in n[1]:
                    pred[i] = "ENTER" # LSTM prediction logic always assumes 'ENTER' if prob > thresh

            # 5. Get cycle counts from the pipeline simulator
            _, cycles_rule, _ = simulate_pipeline_table(
                rule_instructions, truth, truth, flush_penalty
            )
            _, cycles_lstm, _ = simulate_pipeline_table(
                lstm_instructions, truth, pred, flush_penalty
            )

            # 6. Store results
            results.append({
                "num_lines": num_lines,
                "cycles_rule": cycles_rule,
                "cycles_lstm": cycles_lstm
            })
        except Exception as e:
            # Skip this sample if an error occurs (e.g., parsing error)
            print(f"\nWarning: Skipping a sample due to error: {e}")
            pass

    return pd.DataFrame(results)

def plot_cycles_vs_lines(data: pd.DataFrame):
    """
    Plots the average cycles vs. number of lines for both models.

    Args:
        data (pd.DataFrame): The DataFrame from generate_simulation_data.
    """
    if data.empty:
        print("No data was generated. Cannot plot.")
        return

    print("\nGenerating plot...")
    
    # --- Data Aggregation ---
    # A single line count (e.g., 10 lines) might have many samples.
    # We group by the line count and find the *average* cycles for each.
    agg_data = data.groupby('num_lines')[['cycles_rule', 'cycles_lstm']].mean().reset_index()
    agg_data = agg_data.sort_values(by='num_lines')

    # --- Plotting ---
    plt.figure(figsize=(12, 7))
    
    # Plot Baseline (Rule-Based)
    plt.plot(
        agg_data['num_lines'], 
        agg_data['cycles_rule'], 
        marker='o', 
        linestyle='-',
        color = "blue", 
        linewidth=2,
        label='Baseline (Rule-Based)'
    )
    
    # Plot LSTM Model
    plt.plot(
        agg_data['num_lines'], 
        agg_data['cycles_lstm'], 
        marker='o', 
        linestyle='-', 
        color = 'red',
        linewidth=2,
        label='LSTM Model'
    )
    
    # --- Formatting ---
    plt.title('Model Performance vs. Code Complexity', fontsize=16)
    plt.xlabel('Number of Code Lines (Complexity)', fontsize=12)
    plt.ylabel('Average Total Cycles (Performance)', fontsize=12)
    plt.legend(fontsize=10)
    plt.grid(True, which='both', linestyle=':', linewidth=0.5)
    plt.tight_layout()
    
    # Save the plot as a file
    plot_filename = "model_performance_vs_lines.png"
    plt.savefig(plot_filename)
    print(f"Plot saved to {plot_filename}")
    
    # Display the plot
    plt.show()

# --- Main execution ---
if __name__ == "__main__":
    # These files must exist in the same directory:
    # cfg_lstm_model.keras, cfg_lstm_tokenizer.pkl, cfg_lstm_meta.pkl
    
    artifacts_prefix = "cfg_lstm"
    
    try:
        print(f"Loading model artifacts with prefix: {artifacts_prefix}...")
        model, tokenizer, meta = load_artifacts(artifacts_prefix)
        print("Model artifacts loaded successfully.")
    except Exception as e:
        print(f"Fatal Error: Could not load model artifacts.")
        print(f"Make sure '{artifacts_prefix}_model.keras', '{artifacts_prefix}_tokenizer.pkl', and '{artifacts_prefix}_meta.pkl' exist.")
        print(f"Details: {e}")
        exit()

    # Generate data (you can increase num_samples for a smoother graph)
    sim_data = generate_simulation_data(model, tokenizer, meta, num_samples=500)

    if not sim_data.empty:
        # Plot the results
        plot_cycles_vs_lines(sim_data)
    else:
        print("Simulation finished, but no data was collected. Check for errors.")