# Loss

`expected_residuals` is shared by training, Gauss–Newton and conditional
evaluation. It includes disaster branches and combines two-stage residuals
after averaging inside terms.

The default `compute_loss` squares expected residuals, averages over states,
and takes a weighted mean over equations. See the [config reference](../config_reference.md)
for aggregation choices and [Composite loss](../training/composite_loss.md)
for optional priors. Unsupported step/loss combinations fail at setup.

::: deqn_jax.training.loss

::: deqn_jax.training.composite_loss
