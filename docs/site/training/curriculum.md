# Curriculum & warm start

## Shock curriculum

Training with full-magnitude shocks from step 0 often diverges. The
shock curriculum ramps shock magnitude from a small fraction up to 1.0
over the first N episodes:

```yaml
curriculum_episodes: 200
curriculum_start: 0.1     # start at 10% of full magnitude
```

After episode `curriculum_episodes`, shocks are at full scale.

## Warm start

Two flavours:

### `warm_start: true`

Fits the network to the **steady-state policy** via L-BFGS (up to
100 iterations in the default helper). This pre-fit approximates a constant
function; its final error and iteration count are reported.

```yaml
warm_start: true
```

For `network.type: linear_plus_mlp` or `disaster_policy_net`, warm start is
**automatically skipped** — the residual architecture already starts at the linear
policy by construction.

### `warm_start_dynare: <path>`

With `warm_start: true`, imports a Dynare-solved linear policy and fits the
network to it using Adam. `warm_start_linearize: true` instead uses an
in-framework linearization. Both local-rule fits are rejected for sequence
networks, which support only the constant steady-state fit. For
research workflows where Dynare is the ground truth.

## SS reset fraction

```yaml
ss_reset_frac: 0.15
```

A fraction of batch trajectories re-initialize from a noisy steady
state instead of continuing from the preceding cycle. Resets are not applied
when `initialize_each_episode` redraws the whole batch. They can improve
coverage, but do not guarantee that trajectories stay inside training support.
