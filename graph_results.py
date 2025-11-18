import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D # Import for 3D plotting
import os

# --- CONFIGURATION ---
INPUT_CSV_FILE = 'epoch_sweep_results_sina.csv'
OUTPUT_IMAGE_FILE = 'sweep_graph_3D.png' # New output file name

# Define the dataset order for columns
DATASET_ORDER = ['cifar10', 'cifar100', 'mnist']

# --- END CONFIGURATION ---

def create_3d_plot(csv_file, output_image):
    """
    Reads the epoch CSV and generates a 2x3 grid of 3D surface plots
    showing final performance vs. (alpha, beta).
    """
    
    # 1. Read and Process Data
    if not os.path.exists(csv_file):
        print(f"Error: Input file not found: {csv_file}")
        print("Please run `parse_epoch_logs.py` first.")
        return
        
    try:
        df = pd.read_csv(csv_file)
    except Exception as e:
        print(f"Error reading CSV: {e}")
        return

    # Convert types for plotting
    df['alpha'] = df['alpha'].astype(float)
    df['beta'] = df['beta'].astype(float)
    
    # Calculate log10(loss)
    df['log_loss'] = np.log10(df['loss'])

    # 2. Get FINAL epoch data and average across trials
    # Find the last epoch number
    max_epoch = df['epoch'].max()
    print(f"Analyzing final performance at Epoch {max_epoch}...")
    
    # Filter for only the last epoch
    df_final = df[df['epoch'] == max_epoch]
    
    # Group by (dataset, alpha, beta) and average the 'trial' runs
    df_agg = df_final.groupby(['dataset', 'alpha', 'beta']).agg(
        mean_log_loss=('log_loss', 'mean'),
        mean_val_acc=('val_accuracy', 'mean')
    ).reset_index()

    # 3. Create the 2x3 Plot
    fig = plt.figure(figsize=(22, 12)) # Make figure larger for 3D
    fig.suptitle('SINA Optimizer Hyperparameter Sweep (Final Performance)', fontsize=20, y=1.0)

    for col_idx, dataset in enumerate(DATASET_ORDER):
        
        # Filter data for the current dataset
        dataset_data = df_agg[df_agg['dataset'] == dataset]
        
        if dataset_data.empty:
            print(f"Warning: No final data found for dataset '{dataset}'")
            continue
            
        # 4. Create the X, Y, Z grids for the surface plot
        # We use pivot_table to create the Z grid (2D array of values)
        try:
            # --- CHANGED: Flipped index and columns ---
            z_loss_grid = dataset_data.pivot_table(
                index='alpha', columns='beta', values='mean_log_loss'
            )
            z_acc_grid = dataset_data.pivot_table(
                index='alpha', columns='beta', values='mean_val_acc'
            )
            # ------------------------------------------
            
            # Create the X (beta) and Y (alpha) grids from the pivot table's index/columns
            # X (columns) is now Beta, Y (index) is now Alpha
            X, Y = np.meshgrid(z_loss_grid.columns, z_loss_grid.index)
            
            # Get Z values (must match X and Y shape)
            Z_loss = z_loss_grid.values
            Z_acc = z_acc_grid.values
            
        except Exception as e:
            print(f"Error creating pivot table for {dataset}: {e}")
            continue

        # --- (a) Top Row: Training Loss (3D) ---
        ax_loss = fig.add_subplot(2, 3, col_idx + 1, projection='3d')
        ax_loss.set_title(f"{dataset.upper()} - Final Loss", pad=20)
        
        # Plot the surface
        ax_loss.plot_surface(X, Y, Z_loss, cmap='viridis', edgecolor='none')
        
        # --- CHANGED: Swapped labels ---
        ax_loss.set_xlabel(r'Beta ($\beta$)')
        ax_loss.set_ylabel(r'Alpha ($\alpha$)')
        # -------------------------------
        ax_loss.set_zlabel(r'Final $log_{10}(Loss)$')
        ax_loss.view_init(elev=30, azim=45) # Set a good viewing angle
        
        # --- (b) Bottom Row: Test Accuracy (3D) ---
        ax_acc = fig.add_subplot(2, 3, col_idx + 4, projection='3d')
        ax_acc.set_title(f"{dataset.upper()} - Final Accuracy", pad=20)

        # Plot the surface
        ax_acc.plot_surface(X, Y, Z_acc, cmap='cividis', edgecolor='none')

        # --- CHANGED: Swapped labels ---
        ax_acc.set_xlabel(r'Beta ($\beta$)')
        ax_acc.set_ylabel(r'Alpha ($\alpha$)')
        # -------------------------------
        ax_acc.set_zlabel('Final Test Accuracy')
        ax_acc.view_init(elev=30, azim=135) # Set a good viewing angle
    
    # 5. Adjust layout and save
    plt.tight_layout()
    # Adjust layout again to make room for suptitle and add spacing
    fig.subplots_adjust(top=0.90, hspace=0.2, wspace=0.1) 
    
    try:
        plt.savefig(output_image)
        print(f"3D Graph successfully saved to: {output_image}")
    except Exception as e:
        print(f"Error saving image: {e}")

# --- SCRIPT ENTRY POINT ---
if __name__ == "__main__":
    create_3d_plot(INPUT_CSV_FILE, OUTPUT_IMAGE_FILE)
