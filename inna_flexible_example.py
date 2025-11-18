"""
This is the FINAL, optimized version of the INNA flexible example.

It combines all features:
- Handles MNIST, CIFAR-10, and CIFAR-100
- Accepts all hyperparameters (alpha, beta, lr, etc.) from argparse
- Fixes the INNAOptimizer `global_step` bug
- Uses a `tf.data` pipeline for efficient data loading
- Includes logic to prevent divide-by-zero on small datasets
- ADDED [DEBUG] print statements to verify execution
"""

from __future__ import division, print_function, absolute_import

import tensorflow_datasets as tfds
import numpy as np
import argparse # To select dataset
# Use tf.compat.v1 to run TF 1.x code
import tensorflow.compat.v1 as tf
from inna import INNAOptimizer

# --- CRITICAL ---
# This code is TF 1.x. We must disable eager execution.
tf.disable_eager_execution()

# --- 1. Argument Parsing ---
def parse_arguments():
    """Parses command-line arguments."""
    print(">>> [DEBUG] Parsing arguments...")
    parser = argparse.ArgumentParser(description="Flexible INNA GPU Example")
    parser.add_argument(
        '--dataset', 
        type=str, 
        default='cifar10', 
        choices=['mnist', 'cifar10', 'cifar100'],
        help='Dataset to use (mnist, cifar10, or cifar100)'
    )
    parser.add_argument(
        '--learning_rate', type=float, default=0.01, help='Initial learning rate'
    )
    parser.add_argument(
        '--num_epochs', type=int, default=20, help='Number of epochs to train'
    )
    parser.add_argument(
        '--batch_size', type=int, default=128, help='Training batch size'
    )
    parser.add_argument(
        '--dropout', type=float, default=0.25, help='Dropout rate'
    )
    parser.add_argument(
        '--alpha', type=float, default=0.5, help='INNA optimizer alpha value'
    )
    parser.add_argument(
        '--beta', type=float, default=0.1, help='INNA optimizer beta value'
    )
    return parser.parse_args()


# --- 2. Data Loading (NEW tf.data Pipeline) ---

def create_dataset_fn(dataset_name, batch_size, mode):
    """
    Returns an input_fn for tf.estimator that uses tf.data.
    This is much more efficient than loading to NumPy.
    """
    print(f">>> [DEBUG] Creating dataset_fn for mode: {mode}")
    def _dataset_fn():
        print(f">>> [DEBUG] _dataset_fn called for mode: {mode}")
        # Load the dataset
        split = 'train' if mode == tf.estimator.ModeKeys.TRAIN else 'test'
        ds = tfds.load(
            dataset_name,
            split=split,
            shuffle_files=(mode == tf.estimator.ModeKeys.TRAIN),
            as_supervised=True
        )

        # 1. Preprocessing
        def _preprocess(image, label):
            """Preprocesses a single image-label pair."""
            # Cast image to float32
            image = tf.cast(image, tf.float32)
            
            if dataset_name == 'mnist':
                # Reshape from (28, 28, 1) to (784,) for the model
                image = tf.reshape(image, (784,))
            else:
                # Normalize CIFAR to [0, 1]
                image = image / 255.0
            
            # Cast label to int32
            label = tf.cast(label, tf.int32)
            
            # Estimator expects features as a dictionary
            return {'images': image}, label

        ds = ds.map(_preprocess, num_parallel_calls=tf.data.experimental.AUTOTUNE)

        # 2. Shuffling and Batching
        if mode == tf.estimator.ModeKeys.TRAIN:
            print(f">>> [DEBUG] Shuffling and repeating for TRAIN mode...")
            ds = ds.shuffle(buffer_size=10000)
            ds = ds.repeat() # Repeat indefinitely for training
        
        ds = ds.batch(batch_size)
        ds = ds.prefetch(buffer_size=tf.data.experimental.AUTOTUNE)
        
        return ds
    
    return _dataset_fn

# --- Helper function to get dataset info ---
def get_dataset_info(dataset_name):
    """Gets class count and example count for the dataset."""
    print(f">>> [DEBUG] Getting info for dataset: {dataset_name}")
    ds_info = tfds.builder(dataset_name).info
    num_classes = ds_info.features['label'].num_classes
    num_train_examples = ds_info.splits['train'].num_examples
    
    return num_classes, num_train_examples

# --- 3. Network Definition ---
def conv_net(x_dict, n_classes, dropout, reuse, is_training, dataset_name):
    """
    The main CNN model. It now handles both MNIST and CIFAR shapes.
    """
    with tf.variable_scope('ConvNet', reuse=reuse):
        x = x_dict['images']

        # Adapt input shape based on dataset
        if dataset_name == 'mnist':
            # Input is (B, 784), reshape to 4D for conv layers
            x = tf.reshape(x, shape=[-1, 28, 28, 1])
        # else: CIFAR data is already (B, 32, 32, 3) and is compatible

        # Convolution Layer with 32 filters and a kernel size of 5
        conv1 = tf.layers.conv2d(x, 32, 5, activation=tf.nn.relu)
        conv1 = tf.layers.max_pooling2d(conv1, 2, 2)

        # Convolution Layer with 64 filters and a kernel size of 3
        conv2 = tf.layers.conv2d(conv1, 64, 3, activation=tf.nn.relu)
        conv2 = tf.layers.max_pooling2d(conv2, 2, 2)

        # Flatten the data
        fc1 = tf.layers.flatten(conv2)

        # Fully connected layer
        fc1 = tf.layers.dense(fc1, 1024)
        fc1 = tf.layers.dropout(fc1, rate=dropout, training=is_training)

        # Output layer
        out = tf.layers.dense(fc1, n_classes)

    return out


# --- 4. Estimator Model Function (model_fn) ---
def model_fn(features, labels, mode, params):
    """
    Model function for tf.estimator.
    """
    print(f"\n>>> [DEBUG] model_fn called with mode: {mode}")
    
    # Get hyperparameters from params dict
    dropout = params['dropout']
    num_classes = params['num_classes']
    dataset_name = params['dataset_name']
    learning_rate = params['learning_rate']
    log_every_n_steps = params['log_every_n_steps']
    alpha = params['alpha']
    beta = params['beta']

    # Build the network
    # We need both train and test graphs
    print(">>> [DEBUG] Building conv_net for TRAIN...")
    logits_train = conv_net(features, num_classes, dropout, reuse=False,
                            is_training=True, dataset_name=dataset_name)
    print(">>> [DEBUG] Building conv_net for TEST...")
    logits_test = conv_net(features, num_classes, dropout, reuse=True,
                           is_training=False, dataset_name=dataset_name)

    pred_classes = tf.argmax(logits_test, axis=1)

    # PREDICT mode
    if mode == tf.estimator.ModeKeys.PREDICT:
        print(">>> [DEBUG] Returning EstimatorSpec for PREDICT mode.")
        return tf.estimator.EstimatorSpec(mode, predictions=pred_classes)

    # Define loss for both TRAIN and EVAL
    loss_op = tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(
        logits=logits_train, labels=tf.cast(labels, dtype=tf.int32)))

    # TRAIN mode
    if mode == tf.estimator.ModeKeys.TRAIN:
        print(">>> [DEBUG] Inside TRAIN block.")
        optimizer = INNAOptimizer(lr=learning_rate, alpha=alpha, beta=beta, decay=1., decaypower=1./2)
        
        # Get the global step tensor
        gs = tf.train.get_global_step()

        # Original optimizer op
        print(">>> [DEBUG] Creating optimizer.minimize op...")
        optimizer_op = optimizer.minimize(loss_op,
                                          global_step=gs)

        # --- !! CRITICAL FIX !! ---
        # The custom INNAOptimizer is not incrementing the global step.
        # We create a new op to increment it by 1 and group it
        # with the optimizer's op. This solves the "stuck at step 0" error.
        print(">>> [DEBUG] Applying global_step increment fix...")
        with tf.control_dependencies([optimizer_op]):
            train_op = tf.assign_add(gs, 1)
        print(">>> [DEBUG] Fix applied.")
        # --- END FIX ---

        # --- Logging Hook for Loss and Accuracy ---
        print(">>> [DEBUG] Creating logging hook...")
        # Calculate training accuracy (on the training batch)
        train_pred_classes = tf.argmax(logits_train, axis=1)
        train_acc_op = tf.metrics.accuracy(labels=labels, predictions=train_pred_classes)

        # Create the hook to log loss and accuracy
        logging_hook = tf.estimator.LoggingTensorHook(
            tensors={'loss': loss_op, 'train_accuracy': train_acc_op[0]},
            every_n_iter=log_every_n_steps
        )
        
        # We must bundle the accuracy update op with the train_op
        with tf.control_dependencies([train_op]):
            train_op_with_acc = train_acc_op[1] # The update_op

        print(">>> [DEBUG] Returning EstimatorSpec for TRAIN mode.")
        return tf.estimator.EstimatorSpec(
            mode=mode,
            loss=loss_op,
            train_op=train_op_with_acc,
            training_hooks=[logging_hook]
        )

    # EVAL mode
    # (This is mode == tf.estimator.ModeKeys.EVAL)
    print(">>> [DEBUG] Inside EVAL block.")
    print(">>> [DEBUG] Creating accuracy metric...")
    acc_op = tf.metrics.accuracy(labels=labels, predictions=pred_classes)
    eval_metric_ops = {'accuracy': acc_op}
    
    print(">>> [DEBUG] Returning EstimatorSpec for EVAL mode.")
    return tf.estimator.EstimatorSpec(
        mode=mode,
        loss=loss_op,
        eval_metric_ops=eval_metric_ops
    )

# --- 5. Main Execution ---
def main():
    """Main function to parse args, build, train, and eval model."""
    # Parse args inside main for cleaner code
    args = parse_arguments()
    print(">>> [DEBUG] Arguments parsed.")

    # Get dataset info
    num_classes, num_train_examples = get_dataset_info(args.dataset)

    # --- Use your smart step calculation ---
    # Calculate steps
    steps_per_epoch = num_train_examples // args.batch_size
    # Handle division by zero if batch size is larger than dataset
    if steps_per_epoch == 0:
        steps_per_epoch = 1
        
    num_total_steps = args.num_epochs * steps_per_epoch
    log_every_n_steps = 10 * steps_per_epoch # Log every 10 epochs
    if log_every_n_steps == 0:
        log_every_n_steps = 1
    # --- End of your enhanced logic ---

    # Print configuration
    print("--- Configuration ---")
    print(f"Dataset: {args.dataset}")
    print(f"Num Classes: {num_classes}")
    print(f"Learning Rate: {args.learning_rate}")
    print(f"Batch Size: {args.batch_size}")
    print(f"Dropout Rate: {args.dropout}")
    print(f"INNA Alpha: {args.alpha}")
    print(f"INNA Beta: {args.beta}")
    print(f"Num Epochs: {args.num_epochs}")
    print(f"Steps per Epoch: {steps_per_epoch}")
    print(f"Total Train Steps: {num_total_steps}")
    print(f"Logging every: {log_every_n_steps} steps (10 epochs)")
    print("---------------------")


    # Pass all params to the model_fn
    params = {
        'learning_rate': args.learning_rate,
        'dropout': args.dropout,
        'num_classes': num_classes,
        'dataset_name': args.dataset,
        'log_every_n_steps': log_every_n_steps,
        'alpha': args.alpha,
        'beta': args.beta
    }
    print(">>> [DEBUG] Params dictionary created.")

    # Build the Estimator
    model = tf.estimator.Estimator(model_fn, params=params)
    print(">>> [DEBUG] tf.estimator.Estimator built.")

    # Create the input functions
    input_fn_train = create_dataset_fn(
        args.dataset, 
        args.batch_size, 
        tf.estimator.ModeKeys.TRAIN
    )

    input_fn_test = create_dataset_fn(
        args.dataset,
        args.batch_size,
        tf.estimator.ModeKeys.EVAL
    )
    print(">>> [DEBUG] Input functions created.")

    # Train the Model
    print("Starting model training...")
    model.train(input_fn_train, steps=num_total_steps)
    print("Training complete.")

    # Evaluate the Model
    print("Starting model evaluation...")
    e = model.evaluate(input_fn_test)
    print("Evaluation complete.")

    # Correctly print the final accuracy from the evaluation dictionary
    print(f"Final Testing Accuracy: {e['accuracy']}")

if __name__ == '__main__':
    print(">>> [DEBUG] Script execution started.")
    main()
    print(">>> [DEBUG] Script execution finished.")
