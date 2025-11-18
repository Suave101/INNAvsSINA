import os
import re
import csv
import glob

# --- CONFIGURATION ---
LOG_ROOT_DIR = 'logs_tf2_sweep'
OUTPUT_CSV_FILE = 'epoch_sweep_results_inna.csv'
# ---------------------

def parse_all_epoch_logs(root_dir, output_file):
    """
    Finds all log files, parses them for epoch-by-epoch data,
    and saves the results to a single large CSV.
    """
    
    # 1. Define Regex Patterns
    
    # Parses the file path to get parameters
    # os.sep handles both / and \
    path_pattern_str = (
        f"dataset_(.*?)"
        f"{re.escape(os.path.sep)}trial_(.*?)"
        f"{re.escape(os.path.sep)}log_alpha-(.*?)_beta-(.*?).txt"
    )
    path_re = re.compile(path_pattern_str)
    
    # Parses the Keras verbose=2 output line
    # Example: "Epoch 1/200 - 5s - loss: 0.2345 - ... - val_accuracy: 0.9834"
    # (We also handle the two-line format just in case)
    epoch_re = re.compile(
        r"Epoch (\d+)/\d+.*?\n" # Line 1: "Epoch X/Y"
        r".*? - loss: ([\d.eE+-]+) - .*? - val_accuracy: ([\d.eE+-]+)", # Line 2: "steps - ... - loss: ... - val_accuracy: ..."
        re.DOTALL # Make . match newline
    )
    
    # Fallback for single-line format
    epoch_re_single = re.compile(
         r"Epoch (\d+)/\d+ - .*?s - loss: ([\d.eE+-]+) - .*? - val_accuracy: ([\d.eE+-]+)"
    )

    results = []
    
    # 2. Find all log files recursively
    search_path = os.path.join(root_dir, '**', '*.txt')
    log_files = glob.glob(search_path, recursive=True)
    
    if not log_files:
        print(f"Error: No log files found in directory: {root_dir}")
        return

    print(f"Found {len(log_files)} log files. Starting epoch parsing...")

    # 3. Loop through each file and parse it
    for i, log_path in enumerate(log_files):
        
        if (i + 1) % 100 == 0:
            print(f"  Processed {i+1}/{len(log_files)} files...")
            
        # Parse the path
        path_match = path_re.search(log_path)
        if not path_match:
            print(f"Warning: Could not parse parameters from path: {log_path}")
            continue
            
        dataset, trial, alpha, beta = path_match.groups()
        
        # Parse the file content
        try:
            with open(log_path, 'r') as f:
                content = f.read()
        except Exception as e:
            print(f"Warning: Could not read file {log_path}: {e}")
            continue

        # Find all epoch matches in the content
        matches = epoch_re.findall(content)
        if not matches:
            matches = epoch_re_single.findall(content) # Try single-line format
            
        if not matches:
            print(f"Warning: No epoch data found in {log_path}. File might be from a failed run.")
            continue

        for (epoch, loss, val_accuracy) in matches:
            results.append([
                dataset, 
                trial, 
                alpha, 
                beta, 
                int(epoch), 
                float(loss), 
                float(val_accuracy)
            ])

    # 4. Write all results to the output CSV file
    if not results:
        print("No results found. CSV file will not be created.")
        return

    try:
        with open(output_file, 'w', newline='') as f:
            writer = csv.writer(f)
            
            # Write the header row
            writer.writerow([
                'dataset', 
                'trial', 
                'alpha', 
                'beta', 
                'epoch', 
                'loss', 
                'val_accuracy'
            ])
            
            # Write all the data rows
            writer.writerows(results)
            
        print(f"\nSuccessfully parsed {len(results)} epoch-rows from {len(log_files)} logs.")
        print(f"Detailed epoch data saved to: {output_file}")
        
    except Exception as e:
        print(f"Error writing to CSV file: {e}")


# --- SCRIPT ENTRY POINT ---
if __name__ == "__main__":
    if not os.path.isdir(LOG_ROOT_DIR):
        print(f"Error: Log directory not found: '{LOG_ROOT_DIR}'")
        print("Please run manager.py first to generate logs.")
    else:
        parse_all_epoch_logs(LOG_ROOT_DIR, OUTPUT_CSV_FILE)
