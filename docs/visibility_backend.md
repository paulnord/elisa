# Experimental compact visibility backend

The default ELISa light-curve fit remains unchanged. Select the optional
backend for an existing least-squares or MCMC fit by passing:

```python
task.fit(x0, visibility_backend="compact")
```

Omit the keyword, or pass `visibility_backend="stock"`, for the original
calculation. The fitting algorithm (`least_squares` or `mcmc`) does not
change. Direct light-curve observers also accept
`visibility_backend="compact"`.

The compact backend is serial-only for now: both
`NUMBER_OF_PROCESSES` and `NUMBER_OF_MCMC_PROCESSES` must be 1.
It does not change either setting. Unsupported binary configurations
(eccentric or nonsynchronous systems, spots or pulsations) retain the
original visibility calculation. Radial-velocity fits do not accept
this option. The optimizer's independent MCMC physical-initialization
checks remain stock; actual likelihood evaluations use the selection.

This branch contains an explicit, fit-local selection and the
previously tested compact index and projected area kernels.
The default path does not activate them. The focused native tests are:

```sh
python -m pytest -q tests/tests_analytics/test_visibility_backend.py
```

The RT LMi four-passband fit and seeded short MCMC were tested for
numerical equivalence. The short chain is a regression check, not
posterior convergence. Parallel compact operation and the complete
atmosphere-table/Windows matrix have not yet been qualified.
