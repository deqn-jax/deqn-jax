# Models

Built-in models load lazily from `_BUILTIN_MODELS` in
`src/deqn_jax/models/__init__.py`. Each package exports `MODEL` and supplies a
`DESCRIPTION` in its `variables.py`. External models use `register_model` at
runtime. Both paths feed `load_model` and `list_models`.

Use `deqn-jax list` and `deqn-jax info brock_mirman` for the current inventory
and calibration. See [Implementing a model](../models/implementing.md).

::: deqn_jax.models

::: deqn_jax.models.variable_spec
