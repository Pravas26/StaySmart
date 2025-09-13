"""
Utility functions for Airbnb Dynamic Pricing Engine
- YAML loading
- Directory creation
- Logging setup
"""

import yaml
import os
import logging

# -----------------------------
# YAML helpers
# -----------------------------
def load_yaml(path):
    """
    Load a YAML file and return as a dictionary.
    
    Example:
        config = load_yaml('config/paths.yaml')
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"YAML file not found: {path}")
    with open(path, 'r') as f:
        return yaml.safe_load(f)

def save_yaml(data, path):
    """
    Save a dictionary as a YAML file.
    
    Example:
        save_yaml(config, 'config/new_params.yaml')
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        yaml.dump(data, f, default_flow_style=False)

# -----------------------------
# Directory helpers
# -----------------------------
def ensure_dir(path):
    """
    Ensure that a directory exists; create if it does not.
    
    Example:
        ensure_dir('data/processed/')
    """
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)

# -----------------------------
# Logging helpers
# -----------------------------
def setup_logging(log_file=None, level=logging.INFO):
    """
    Set up a basic logger.
    
    Example:
        logger = setup_logging('logs/pipeline.log')
        logger.info("Pipeline started")
    """
    logger = logging.getLogger()
    logger.setLevel(level)

    # Avoid adding multiple handlers in Jupyter or repeated calls
    if not logger.handlers:
        # Console handler
        ch = logging.StreamHandler()
        ch.setLevel(level)
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        ch.setFormatter(formatter)
        logger.addHandler(ch)

        # File handler
        if log_file:
            ensure_dir(os.path.dirname(log_file))
            fh = logging.FileHandler(log_file)
            fh.setLevel(level)
            fh.setFormatter(formatter)
            logger.addHandler(fh)

    return logger
