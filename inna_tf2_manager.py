"""
This is the refactored TF 2.x "all-in-one" manager script.

- It uses the modern Keras API (tf.keras.Model, model.fit()).
- It SOLVES the CUDA 10 vs A100 incompatibility.
- It SOLVES the "global_step" bug.
- It IMPORTS the refactored TF 2.x INNAOptimizer.
- It runs the FULL 1500-experiment sweep.
- It keeps the 4-GPU manager/worker architecture.
- *** DEADLOCK FIX: All TF imports are moved *inside* the worker
-    to prevent the manager from causing a GPU deadlock. ***
"""

from __future__ import division, print_function, absolute_import

# --- PURE PYTHON IMPORTS (FOR MANAGER) ---
import sys
import os
import subprocess
import threading
from queue import Queue
from concurrent.futures import ThreadPoolExecutor
import argparse


# ---
# --- TENSORFLOW 2.x "WORKER" CODE
# ---

# --- REMOVED: get_dataset_info function (buggy) ---

def create_dataset(dataset_name, batch_size, mode, tfds):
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
        lambda img, lbl: _preprocess(img, lbl, tfds), 
        num_parallel_calls=tfds.data.AUTOTUNE
    )
    
    if mode == 'train':
        ds = ds.shuffle(buffer_size=10000)
        ds = ds.repeat()
    
    ds = ds.batch(batch_size)
    ds = ds.prefetch(buffer_size=tfds.data.experimental.AUTOTUNE)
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
    
    # --- UPDATED: Use your new INNAOptimizer ---
    optimizer = INNAOptimizer(
        learning_rate=learning_rate,
        alpha=alpha,
        beta=beta
    )
    # --- END UPDATE ---
    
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
    # The Manager process will *not* import these.
    # Only the worker process will, inside its isolated GPU env.
    import tensorflow_datasets as tfds
    import numpy as np
    import tensorflow as tf
    from inna import INNAOptimizer
    # --- END FIX ---

    print(f"--- WORKER START: {args.dataset}, Trial={args.trial}, Alpha={args.alpha}, Beta={args.beta} ---")

    # --- !! CRITICAL FIX: Load data info *after* download !! ---
    print(f"WORKER: Loading/verifying dataset info for: {args.dataset}")
    # This one call will download the data if needed AND return the info
    # We load a single element ('train[:1]') just to get the info object
    (_, ds_info) = tfds.load(
        args.dataset,
        split='train[:1]', # Load just one example to get info
        with_info=True,
        as_supervised=True
    )
    
    num_classes = ds_info.features['label'].num_classes
    num_train_examples = ds_info.splits['train'].num_examples
    if args.dataset == 'mnist':
        input_shape = (28, 28, 1)
    else:
        input_shape = (32, 32, 3)
    print("WORKER: Dataset info loaded.")
    # --- END FIX ---
    
    steps_per_epoch = num_train_examples // args.batch_size
    if steps_per_epoch == 0: steps_per_epoch = 1
    
    # 2. Create datasets
    # Pass the imported 'tf' and 'tfds' modules
    ds_train = create_dataset(args.dataset, args.batch_size, 'train', tfds)
    ds_test = create_dataset(args.dataset, args.batch_size, 'test', tfds)

    # 3. Build and summarize model
    model = build_model(
        num_classes, 
        input_shape, 
        args.dropout, 
        args.learning_rate, 
        args.alpha, 
        args.beta,
        tf,           # Pass imported module
        INNAOptimizer # Pass imported module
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
# --- PYTHON "MANAGER" CODE
# ---

print_lock = threading.Lock()

def run_experiment(config, gpu_id):
    """
    This function is run in a THREAD.
    It builds a command, sets the GPU, and runs one experiment.
    """
    dataset = config['dataset']
    trial = config['trial']
    alpha = config['alpha']
    beta = config['beta']
    
    # Create a unique log directory
    log_dir = f"logs_tf2_sweep/dataset_{dataset}/trial_{trial}"
    os.makedirs(log_dir, exist_ok=True)
    log_file_path = f"{log_dir}/log_alpha-{alpha}_beta-{beta}.txt"

    # Build the command
    command = [
        'python',
        __file__, # This file's name
        '--worker',
        '--dataset', dataset,
        '--trial', str(trial),
        '--alpha', str(alpha),
        '--beta', str(beta)
    ]
    
    # Set the environment to pin the job to one GPU
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = str(gpu_id)

    with print_lock:
        print(f"\n[MANAGER] Starting Job on GPU {gpu_id}:")
        print(f"[MANAGER]   Dataset: {dataset}, Trial: {trial}, Alpha: {alpha}, Beta: {beta}")
        print(f"[MANAGER]   Log File: {log_file_path}")

    # Run the subprocess
    try:
        with open(log_file_path, 'w') as log_file:
            process = subprocess.Popen(
                command,
                env=env,
                stdout=log_file,
                stderr=subprocess.STDOUT
            )
            process.wait()
        
        with print_lock:
            if process.returncode == 0:
                print(f"[MANAGER] SUCCESS: Job finished on GPU {gpu_id} (D: {dataset}, A: {alpha}, B: {beta})")
            else:
                print(f"[MANAGER] ERROR: Job FAILED on GPU {gpu_id} (D: {dataset}, A: {alpha}, B: {beta})")
                print(f"[MANAGER]   Check log for details: {log_file_path}")

    except Exception as e:
        with print_lock:
            print(f"[MANAGER] CRITICAL ERROR on GPU {gpu_id}: {e}")

    return gpu_id

def main_manager():
    """
    This is the "BOSS" function.
    Builds the 1500 experiments and runs them on 4 GPUs.
    """
    print("--- TF 2.x SWEEP MANAGER (BOSS) STARTED ---")
    
    # --- RE-ESTABLISH FULL SWEEP ---
    datasets = ['mnist', 'cifar10', 'cifar100']
    trials = [1, 2, 3, 4, 5]
    alphas = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    betas = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    
    # Number of GPUs we have (from Slurm)
    NUM_GPUS = 4
    
    # 1. Build the master list of 1500 experiments
    experiment_queue = Queue()
    total_jobs = 0
    for dataset in datasets:
        for trial in trials:
            for alpha in alphas:
                for beta in betas:
                    config = {
                        'dataset': dataset,
                        'trial': trial,
                        'alpha': f"{alpha:.1f}", # Format to 1 decimal
                        'beta': f"{beta:.1f}"
                    }
                    experiment_queue.put(config)
                    total_jobs += 1
    
    print(f"Manager: Generated {total_jobs} total experiments.")
    
    # 2. Define the worker thread
    def worker(gpu_id):
        """A thread that lives for one GPU, pulling jobs until done."""
        while not experiment_queue.empty():
            try:
                config = experiment_queue.get(timeout=1)
            except:
                return # Queue is empty
                
            run_experiment(config, gpu_id)
            experiment_queue.task_done()
    
    # 3. Launch the 4 worker threads
    with ThreadPoolExecutor(max_workers=NUM_GPUS) as executor:
        futures = [executor.submit(worker, gpu_id) for gpu_id in range(NUM_GPUS)]
        for future in futures:
            future.result()

    print("--- SWEEP MANAGER (BOSS) FINISHED ---")
    print("All 1500 experiments complete.")

# ---
# --- SCRIPT ENTRY POINT
# ---

if __name__ == "__main__":
    
    # This is the "worker"
    if '--worker' in sys.argv:
        # Define the arguments *for the worker*
        # This will now work, as argparse was imported at the top
        parser = argparse.ArgumentParser(description="INNA TF2 Worker")
        parser.add_argument('--worker', action='store_true')
        parser.add_argument('--dataset', type=str, required=True)
        parser.add_argument('--trial', type=int, required=True)
        parser.add_argument('--alpha', type=float, required=True)
        parser.add_argument('--beta', type=float, required=True)
        
        # Hard-code non-swept params
        parser.add_argument('--num_epochs', type=int, default=100) # 100 epochs
        parser.add_argument('--learning_rate', type=float, default=0.01) # INNA default
        parser.add_argument('--batch_size', type=int, default=128)
        parser.add_argument('--dropout', type=float, default=0.25)
        
        args = parser.parse_args()
        main_worker(args)
        
    # This is the "manager"
    else:
        main_manager()