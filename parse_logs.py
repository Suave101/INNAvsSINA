import os
import re
import csv
import glob

# --- CONFIGURATION ---
LOG_ROOT_DIR = 'logs_tf2_sweep_SINA'
OUTPUT_CSV_FILE = 'sweep_results_sina.csv'
# ---------------------

def parse_log_files(root_dir, output_file):
    """
    Finds all log files, parses them, and saves the results to a CSV.
    """
    
    # 1. Define Regex Patterns
    
    # This pattern parses the file path.
    # It dynamically handles path separators (either / or \)
    # It captures: dataset, trial, alpha, beta
    path_pattern_str = (
        f"dataset_(.*?)"
        f"{re.escape(os.path.sep)}trial_(.*?)"
        f"{re.escape(os.path.sep)}log_alpha-(.*?)_beta-(.*?).txt"
    )
    path_re = re.compile(path_pattern_str)
    
    # These patterns parse the content of the log file
    # We use ([\d.eE+-]+) to capture floats, including scientific notation
    loss_re = re.compile(r"Final Testing Loss: ([\d.eE+-]+)")
    acc_re = re.compile(r"Final Testing Accuracy: ([\d.eE+-]+)")

    results = []
    
    # 2. Find all log files recursively
    # We use glob.glob to find all .txt files in all subdirectories
    search_path = os.path.join(root_dir, '**', '*.txt')
    log_files = glob.glob(search_path, recursive=True)
    
    if not log_files:
        print(f"Error: No log files found in directory: {root_dir}")
        print("Please make sure you are running this script from the correct location.")
        return

    print(f"Found {len(log_files)} log files to parse...")

    # 3. Loop through each file and parse it
    for log_path in log_files:
        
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

        loss_match = loss_re.search(content)
        acc_match = acc_re.search(content)
        
        # Get results, or mark as 'FAILED' if lines are not found
        final_loss = loss_match.group(1) if loss_match else 'FAILED'
        final_accuracy = acc_match.group(1) if acc_match else 'FAILED'
        
        # Store the collected data
        results.append([dataset, trial, alpha, beta, final_loss, final_accuracy])

    # 4. Write all results to the output CSV file
    try:
        with open(output_file, 'w', newline='') as f:
            writer = csv.writer(f)
            
            # Write the header row
            writer.writerow([
                'dataset', 
                'trial', 
                'alpha', 
                'beta', 
                'final_loss', 
                'final_accuracy'
            ])
            
            # Write all the data rows
            writer.writerows(results)
            
        print(f"\nSuccessfully parsed {len(results)} logs.")
        print(f"Results saved to: {output_file}")
        
    except Exception as e:
        print(f"Error writing to CSV file: {e}")


# --- SCRIPT ENTRY POINT ---
if __name__ == "__main__":
    os.chdir("/home1/adoyle2025/INNAvsSINA/sinaCode")
    if not os.path.isdir(LOG_ROOT_DIR):
        print(f"Error: Log directory not found: '{LOG_ROOT_DIR}'")
        print("Please run manager.py first to generate logs,")
        print("or make sure LOG_ROOT_DIR is set correctly.")
    else:
        parse_log_files(LOG_ROOT_DIR, OUTPUT_CSV_FILE)
