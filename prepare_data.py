import tensorflow_datasets as tfds
import tensorflow as tf  # Import TF to ensure tfds works correctly
import os

# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

print("Starting dataset preparation...")

datasets_to_prepare = ['mnist', 'cifar10', 'cifar100']

for ds_name in datasets_to_prepare:
    print(f"Preparing '{ds_name}'...")
    try:
        # Load the 'train' split to trigger the full download and prep
        tfds.load(
            ds_name,
            split='train', 
            as_supervised=True
        )
        print(f"Successfully prepared '{ds_name}'.")
    except Exception as e:
        print(f"ERROR preparing '{ds_name}': {e}")

print("\n--- All datasets prepared. ---")
