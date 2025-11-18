"""
This is the refactored TF 2.x "MANAGER" script.

- It builds the 1500-experiment sweep.
- It runs the sweep on 4 GPUs using a ThreadPoolExecutor.
- It launches 'worker.py' as a separate subprocess for each job.
- ** It imports NO TensorFlow code. **
"""

from __future__ import division, print_function, absolute_import

# --- PURE PYTHON IMPORTS (FOR MANAGER) ---
import sys
import os
import subprocess
import threading
from queue import Queue
from concurrent.futures import ThreadPoolExecutor

print_lock = threading.Lock()

def run_experiment(config, gpu_id):
    """
    This function is run in a THREAD.
    It builds a command, sets the GPU, and runs one experiment
    by calling 'worker.py'.
    """
    dataset = config['dataset']
    trial = config['trial']
    alpha = config['alpha']
    beta = config['beta']
    
    # Create a unique log directory
    log_dir = f"logs_tf2_sweep/dataset_{dataset}/trial_{trial}"
    os.makedirs(log_dir, exist_ok=True)
    log_file_path = f"{log_dir}/log_alpha-{alpha}_beta-{beta}.txt"

    # Build the command to run the 'worker.py' script
    command = [
        'python',
        'worker.py',  # <-- CHANGED: Explicitly call worker.py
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
    trials = [1]
    alphas = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    betas = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    
    # Number of GPUs we have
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
    main_manager()
