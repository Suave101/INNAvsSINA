"""
This script adapts the INNA example to be fully flexible, supporting
MNIST, CIFAR-10, and CIFAR-100.

All critical parameters are controllable via command-line arguments.

It logs training loss and accuracy every 10 epochs.

Example (CIFAR-10):
  python inna_flexible_example.py --dataset cifar10 --num_epochs 50

Example (MNIST):
  python inna_flexible_example.py --dataset mnist --learning_rate 0.005

Example (CIFAR-100):
  python inna_flexible_example.py --dataset cifar100 --num_epochs 100 --dropout 0.3
"""

from __future__ import division, print_function, absolute_import

import tensorflow_datasets as tfds
import numpy as np
import argparse # To select dataset
# Use tf.compat.v1 to run TF 1.x code
import tensorflow.compat.v1 as tf
from inna import INNAOptimizer

# --- CRITICAL ---
# This code is TF 1.x. We must disable eager execution,
# which is on by default in modern TensorFlow.
tf.disable_eager_execution()

# --- 1. Argument Parsing ---
parser = argparse.ArgumentParser(description="Flexible INNA Example")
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
# --- ADDED ARGUMENTS for alpha and beta ---
parser.add_argument(
    '--alpha', type=float, default=0.5, help='INNA optimizer alpha value'
)
parser.add_argument(
    '--beta', type=float, default=0.1, help='INNA optimizer beta value'
)
args = parser.parse_args()


# --- 2. Data Loading ---

def dataset_to_numpy(ds, dataset_name):
    """
    Converts a tf.data.Dataset to a pair of NumPy arrays (images, labels).
    Loads the *entire* dataset into RAM.
    
    Handles reshaping for MNIST and normalization for CIFAR.
    """
    images = []
    labels = []
    
    for image, label in tfds.as_numpy(ds):
        if dataset_name == 'mnist':
            # Flatten the (28, 28, 1) image to 784
            # Model will reshape it back to 4D
            images.append(image.reshape(784))
        else:
            # Normalize CIFAR image to [0, 1]
            # Image is already (32, 32, 3)
            images.append(image / 255.0) 
            
        labels.append(label)
        
    # Stack them into single NumPy arrays
    images_np = np.stack(images)
    labels_np = np.stack(labels)
    return images_np, labels_np

def load_data(dataset_name):
    """
    Loads and processes the specified dataset.
    """
    print(f"Loading {dataset_name} data from tensorflow_datasets...")
    
    (ds_train, ds_test), ds_info = tfds.load(
        dataset_name,
        split=['train', 'test'],
        shuffle_files=True,
        as_supervised=True,
        with_info=True,
    )
    
    print("Converting training data to NumPy...")
    train_images, train_labels = dataset_to_numpy(ds_train, dataset_name)
    print(f"Training data shapes: {train_images.shape}, {train_labels.shape}")

    print("Converting test data to NumPy...")
    test_images, test_labels = dataset_to_numpy(ds_test, dataset_name)
    print(f"Test data shapes: {test_images.shape}, {test_labels.shape}")
    print("Data loading complete.")

    if dataset_name == 'mnist':
        num_classes = 10
        input_shape = (28, 28, 1) # Will be reshaped from 784
    elif dataset_name == 'cifar10':
        num_classes = 10
        input_shape = (32, 32, 3)
    else: # cifar100
        num_classes = 100
        input_shape = (32, 32, 3)
        
    return train_images, train_labels, test_images, test_labels, num_classes, input_shape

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
    This has been corrected to handle TRAIN, EVAL, and PREDICT modes properly.
    """
    
    # Get hyperparameters from params dict
    dropout = params['dropout']
    num_classes = params['num_classes']
    dataset_name = params['dataset_name']
    learning_rate = params['learning_rate']
    log_every_n_steps = params['log_every_n_steps']
    # --- ADDED alpha and beta ---
    alpha = params['alpha']
    beta = params['beta']

    # Build the network
    # We need both train and test graphs
    logits_train = conv_net(features, num_classes, dropout, reuse=False,
                            is_training=True, dataset_name=dataset_name)
    logits_test = conv_net(features, num_classes, dropout, reuse=True,
                           is_training=False, dataset_name=dataset_name)

    pred_classes = tf.argmax(logits_test, axis=1)

    # PREDICT mode
    if mode == tf.estimator.ModeKeys.PREDICT:
        return tf.estimator.EstimatorSpec(mode, predictions=pred_classes)

    # Define loss for both TRAIN and EVAL
    loss_op = tf.reduce_mean(tf.nn.sparse_softmax_cross_entropy_with_logits(
        logits=logits_train, labels=tf.cast(labels, dtype=tf.int32)))

    # TRAIN mode
    if mode == tf.estimator.ModeKeys.TRAIN:
        # --- USE alpha and beta arguments ---
        optimizer = INNAOptimizer(lr=learning_rate, alpha=alpha, beta=beta, decay=1., decaypower=1./2)
        train_op = optimizer.minimize(loss_op,
                                      global_step=tf.train.get_global_step())

        # --- Logging Hook for Loss and Accuracy ---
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

        return tf.estimator.EstimatorSpec(
            mode=mode,
            loss=loss_op,
            train_op=train_op_with_acc,
            training_hooks=[logging_hook]
        )

    # EVAL mode
    # (This is mode == tf.estimator.ModeKeys.EVAL)
    acc_op = tf.metrics.accuracy(labels=labels, predictions=pred_classes)
    eval_metric_ops = {'accuracy': acc_op}
    
    return tf.estimator.EstimatorSpec(
        mode=mode,
        loss=loss_op,
        eval_metric_ops=eval_metric_ops
    )

# --- 5. Main Execution ---

# Load the selected data
train_images, train_labels, test_images, test_labels, num_classes, input_shape = load_data(args.dataset)

# Calculate steps
steps_per_epoch = len(train_labels) // args.batch_size
num_total_steps = args.num_epochs * steps_per_epoch
log_every_n_steps = 10 * steps_per_epoch # Log every 10 epochs

# Print configuration
print("--- Configuration ---")
print(f"Dataset: {args.dataset}")
print(f"Num Classes: {num_classes}")
print(f"Learning Rate: {args.learning_rate}")
print(f"Batch Size: {args.batch_size}")
print(f"Dropout Rate: {args.dropout}")
# --- ADDED print config ---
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
    # --- PASS alpha and beta to model_fn ---
    'alpha': args.alpha,
    'beta': args.beta
}

# Build the Estimator
model = tf.estimator.Estimator(model_fn, params=params)

# Define the input function for training
input_fn_train = tf.estimator.inputs.numpy_input_fn(
    x={'images': train_images.astype(np.float32)}, 
    y=train_labels.astype(np.int32),
    batch_size=args.batch_size, 
    num_epochs=None, 
    shuffle=True)

# Train the Model
print("Starting model training...")
model.train(input_fn_train, steps=num_total_steps)
print("Training complete.")

# Define the input function for evaluating
input_fn_test = tf.estimator.inputs.numpy_input_fn(
    x={'images': test_images.astype(np.float32)}, 
    y=test_labels.astype(np.int32),
    batch_size=args.batch_size, 
    shuffle=False)

# Evaluate the Model
print("Starting model evaluation...")
e = model.evaluate(input_fn_test) # Fixed typo here
print("Evaluation complete.")

print(f"Final Testing Accuracy: {e['accuracy']}")