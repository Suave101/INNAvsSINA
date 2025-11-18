"""
This is the refactored TF 2.x "WORKER" script.

- It is called by 'manager.py' as a standalone script.
- It performs all TensorFlow/TFDS/Keras operations.
- It imports TF *inside* main_worker to prevent deadlocks.
- ** It contains the fixes for tf.data.AUTOTUNE and tf.cast. **
"""

from __future__ import division, print_function, absolute_import
import argparse
import sys
import os

# --- TENSORFLOW 2.x "WORKER" CODE ---

def create_dataset(dataset_name, batch_size, mode, tfds, tf): # <-- FIXED: Added 'tf'
    """
    Returns a tf.data.Dataset for Keras model.fit().
    """
    split = 'train' if mode == 'train' else 'test'
    ds = tfds.load(
        dataset_name,
        split=split,
        shuffle_files=(mode == 'train'),
        as_supervised=True
    )
    
    def _preprocess(image, label, tf):
        image = tf.cast(image, tf.float32)
        if dataset_name != 'mnist':
            image = image / 255.0
        label = tf.cast(label, tf.int32)
        return image, label

    # Pass tf to the map function
    ds = ds.map(
        lambda img, lbl: _preprocess(img, lbl, tf), # <-- FIXED: Pass 'tf', not 'tfds'
        num_parallel_calls=tf.data.AUTOTUNE         # <-- FIXED: Use 'tf.data'
    )
    
    if mode == 'train':
        ds = ds.shuffle(buffer_size=10000)
        ds = ds.repeat()
    
    ds = ds.batch(batch_size)
    ds = ds.prefetch(buffer_size=tf.data.AUTOTUNE) # <-- FIXED: Use 'tf.data'
    return ds

def build_model(num_classes, input_shape, dropout, learning_rate, alpha, beta, tf, INNAOptimizer):
    """
    Builds a compiled Keras model, now using INNAOptimizer.
    """
    model = tf.keras.models.Sequential([
        tf.keras.layers.InputLayer(input_shape=input_shape),
        # Handle MNIST 1D->3D reshape inside the model
        tf.keras.layers.Reshape((input_shape[0], input_shape[1], input_shape[2])),
        tf.keras.layers.Conv2D(32, 5, activation='relu'),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Conv2D(64, 3, activation='relu'),
        tf.keras.layers.MaxPooling2D(2, 2),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(1024, activation='relu'),
        tf.keras.layers.Dropout(dropout),
        tf.keras.layers.Dense(num_classes) # Logits
    ])
    
    optimizer = INNAOptimizer(
        learning_rate=learning_rate,
        alpha=alpha,
        beta=beta
    )
    
    model.compile(
        optimizer=optimizer,
        loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=['accuracy']
    )
    return model

def main_worker(args):
    """
    This function is THE WORKER.
    It runs ONE experiment using Keras and INNAOptimizer.
    """
    
    # --- DEADLOCK FIX: Imports moved here ---
    import tensorflow_datasets as tfds
    import numpy as np
    import tensorflow as tf
    from inna import INNAOptimizer
    # --- END FIX ---

    print(f"--- WORKER START: {args.dataset}, Trial={args.trial}, Alpha={args.alpha}, Beta={args.beta} ---")

    # --- Load data info ---
    print(f"WORKER: Loading/verifying dataset info for: {args.dataset}")
    (_, ds_info) = tfds.load(
        args.dataset,
        split='train[:1]', # Load just one example to get info
        with_info=True,
        as_supervised=True,
        download=False
    )
    
    num_classes = ds_info.features['label'].num_classes
    num_train_examples = ds_info.splits['train'].num_examples
    if args.dataset == 'mnist':
        input_shape = (28, 28, 1)
    else:
        input_shape = (32, 32, 3)
    print("WORKER: Dataset info loaded.")
    
    steps_per_epoch = num_train_examples // args.batch_size
    if steps_per_epoch == 0: steps_per_epoch = 1
    
    # 2. Create datasets
    # Pass the imported 'tf' and 'tfds' modules
    ds_train = create_dataset(args.dataset, args.batch_size, 'train', tfds, tf) # <-- FIXED: Pass 'tf'
    ds_test = create_dataset(args.dataset, args.batch_size, 'test', tfds, tf)  # <-- FIXED: Pass 'tf'

    # 3. Build and summarize model
    model = build_model(
        num_classes, 
        input_shape, 
        args.dropout, 
        args.learning_rate, 
        args.alpha, 
        args.beta,
        tf,              # Pass imported module
        INNAOptimizer    # Pass imported module
    )
    model.summary()
    
    # 4. Train the Model
    print("WORKER: Starting model.fit()...")
    
    model.fit(
        ds_train,
        epochs=args.num_epochs,
        steps_per_epoch=steps_per_epoch,
        validation_data=ds_test,
        verbose=2 # Print one line per epoch
    )
    print("WORKER: Training complete.")

    # 5. Evaluate the Model
    print("WORKER: Starting model.evaluate()...")
    final_loss, final_accuracy = model.evaluate(ds_test)
    print("WORKER: Evaluation complete.")

    print(f"--- WORKER FINISH: {args.dataset}, Trial={args.trial}, Alpha={args.alpha}, Beta={args.beta} ---")
    print(f"Final Testing Loss: {final_loss}")
    print(f"Final Testing Accuracy: {final_accuracy}")
    print("--------------------------------------------------\n")
    return final_accuracy

# ---
# --- SCRIPT ENTRY POINT
# ---

if __name__ == "__main__":
    
    # This script is *only* a worker, so we parse args immediately.
    parser = argparse.ArgumentParser(description="INNA TF2 Worker")
    
    # Swept params
    parser.add_argument('--dataset', type=str, required=True)
    parser.add_argument('--trial', type=int, required=True)
    parser.add_argument('--alpha', type=float, required=True)
    parser.add_argument('--beta', type=float, required=True)
    
    # Hard-coded non-swept params
    parser.add_argument('--num_epochs', type=int, default=200)
    parser.add_argument('--learning_rate', type=float, default=0.01)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--dropout', type=float, default=0.25)
    
    args = parser.parse_args()
    main_worker(args)
