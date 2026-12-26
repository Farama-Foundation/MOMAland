# Install

To install MOMAland, use:

```bash
pip install momaland
```

This does not include dependencies for all components of MOMAland (not everything is required for the basic usage, and some can be problematic to install on certain systems).

- `pip install "momaland[testing]"` to install dependencies for API testing.
- `pip install "momaland[learning]"` for learning dependencies. The `all` extra also includes these dependencies.

MOMAland uses **pygame-ce**. It provides the `pygame` import. Installing classic pygame in the same environment can overwrite its files.

MOMAPPO and the MORL examples also need MORL-Baselines. Until [its pygame-ce fix](https://github.com/LucasAlegre/morl-baselines/pull/198) is released, install the full learning setup from the root of this repository in a fresh virtual environment.

```bash
pip install -e ".[all]" -r requirements-learning.txt
```

See the [AEC](https://momaland.farama.org/api/aec) and [Parallel](https://momaland.farama.org/api/parallel) API documentation for usage guides.
