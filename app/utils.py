import pickle
import os
import pandas as pd

def load_pickle(filepath):
    """Loads a pickle file."""
    with open(filepath, 'rb') as f:
        return pickle.load(f)

def load_model_and_transformer():
    """Loads the model and transformer from the app directory."""
    # Assuming app/main.py is the entry point, the paths are relative to where it's run,
    # but let's make it robust.
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, 'model.pkl')
    transformer_path = os.path.join(base_dir, 'transformer.pkl')
    
    model = load_pickle(model_path)
    transformer = load_pickle(transformer_path)
    return model, transformer

def prepare_input_data(customer_dict):
    """Converts a dictionary to a DataFrame suitable for the pipeline."""
    return pd.DataFrame([customer_dict])
