"""
This is the Tensorflow 2.x implementation for the INDIAN algorithm,
refactored as a tf.keras.optimizers.Optimizer.

This class is compatible with the model.fit() Keras API.

The update logic is identical to the original paper.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import tensorflow as tf

class INNAOptimizer(tf.keras.optimizers.Optimizer):
    """
    Optimizer that implements the INNA algorithm (TF 2.x Keras version).
    See [Castera et al., 2019](https://arxiv.org/abs/1905.12278).
    """

    def __init__(self,
                 learning_rate=0.01,
                 alpha=0.5,
                 beta=0.1,
                 decay=1.,
                 decaypower=0.5,
                 speed_ini=1.0,
                 epsilon=1e-8,
                 name="INNA",
                 **kwargs):
        """
        Construct a new INNA optimizer.
        """
        super(INNAOptimizer, self).__init__(name, **kwargs)

        # Store hyperparameters
        self._set_hyper("learning_rate", learning_rate)
        self._set_hyper("alpha", alpha)
        self._set_hyper("beta", beta)
        self._set_hyper("decay", decay)
        self._set_hyper("decaypower", decaypower)
        
        # Store non-hyperparameter attributes
        self._speed_ini = speed_ini
        self._epsilon = epsilon

    def _create_slots(self, var_list):
        """
        Create slot 'v1' for the velocity state.
        """
        for var in var_list:
            # 'v1' will store the velocity
            self.add_slot(var, "v1")

    def _resource_apply_dense(self, grad, var, apply_state=None):
        """
        Update logic for dense variables.
        """
        var_dtype = var.dtype.base_dtype
        
        # Get hyperparameters as tensors
        lr_t = self._get_hyper("learning_rate", var_dtype)
        alpha_t = self._get_hyper("alpha", var_dtype)
        beta_t = self._get_hyper("beta", var_dtype)
        decay_t = self._get_hyper("decay", var_dtype)
        decaypower_t = self._get_hyper("decaypower", var_dtype)
        
        # Get non-hyperparameter attributes as tensors
        speed_ini_t = tf.cast(self._speed_ini, var_dtype)
        epsilon_t = tf.cast(self._epsilon, var_dtype)

        # Get the velocity slot
        v1 = self.get_slot(var, "v1")

        # Get the current iteration (Keras optimizers start at 0)
        # We add 1 to match the original paper's (k+1) logic
        local_step = tf.cast(self.iterations + 1, var_dtype)
        
        # Calculate the decayed learning rate
        effective_lr = lr_t * decay_t / tf.math.pow(local_step, decaypower_t)
        
        # Get the current velocity (v1)
        v_current = v1.read_value()

        # Calculate v_temp based on initialization condition
        v_init = (1. - alpha_t * beta_t) * var - (beta_t**2) * grad + beta_t * speed_ini_t * grad
        
        v_temp = tf.cond(
            tf.math.equal(self.iterations, 0),
            lambda: v_init,
            lambda: v_current
        )

        # Calculate the common term (B from our derivation)
        B = (alpha_t - 1. / beta_t) * var + (1. / beta_t) * v_temp
        
        # Calculate the new velocity
        v_new = v_temp - effective_lr * B
        
        # Calculate the new variable
        # var_new = var - effective_lr * B - effective_lr * beta_t * grad
        # We can write this as an assign_sub for efficiency
        var_delta = effective_lr * B + effective_lr * beta_t * grad
        var_update = var.assign_sub(var_delta, use_locking=self._use_locking)

        # Update the velocity slot
        v1_update = v1.assign(v_new, use_locking=self._use_locking)

        # Return the group of update operations
        return tf.group(var_update, v1_update)

    def _resource_apply_sparse(self, grad, var, indices, apply_state=None):
        raise NotImplementedError("Sparse gradient updates are not supported yet.")

    def get_config(self):
        """
        Keras serialization support.
        """
        config = super(INNAOptimizer, self).get_config()
        config.update({
            "learning_rate": self._serialize_hyperparameter("learning_rate"),
            "alpha": self._serialize_hyperparameter("alpha"),
            "beta": self._serialize_hyperparameter("beta"),
            "decay": self._serialize_hyperparameter("decay"),
            "decaypower": self._serialize_hyperparameter("decaypower"),
            "speed_ini": self._speed_ini,
            "epsilon": self._epsilon,
        })
        return config
