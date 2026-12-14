Expressions Migration
=====================

Bingo's symbolic-regression API is Expression-based. Public objectives and
fitting tools include ``SymbolicRegressor``, ``ExplicitRegression``,
``ImplicitRegression``, ``CustomRegression``, ``ObjectiveData``,
``ScipyFitter``, and ``FitResult``. Evidence estimation is provided by
``SmcEvidenceEstimator`` and ``EvidenceResult``. Import expression generation
and variation from ``bingo.expressions``:

.. code-block:: python

    from bingo.expressions import (
        AGraphExpression,
        AGraphGenerator,
        AGraphCrossover,
        AGraphMutation,
        ComponentGenerator,
        EvolvableExpression,
    )
    from bingo.symbolic_regression import SymbolicRegressor

Removed APIs
------------

``AGraph``, ``Equation``, explicit and implicit training-data containers,
``PairwiseAtomicPotential``, ``PairwiseAtomicTrainingData``, and
``ImplicitRegressionSchmidt`` have been removed. Objectives now receive numeric
arrays directly: ``ExplicitRegression(X, y)`` and
``ImplicitRegression(X, dx_dt)``. Expression fitting accepts those same arrays.

``SymbolicRegressor`` replaces ``stack_size`` with ``min_stack_size`` and
``max_stack_size``, ``use_simplification`` with ``simplification``, and
``metric`` with ``loss``. The removed ``clo_alg`` and ``clo_threshold`` settings
are replaced by expression-owned fitting configured with ``fit_tolerance``.

Generic local optimization
--------------------------

``bingo.local_optimizers`` has been removed with no compatibility module.
``LocalOptimizer``, ``ScipyOptimizer``, ``SmcpyOptimizer``,
``LocalOptFitnessFunction``, and ``NormalizedMarginalLikelihood`` have no
generic replacement. Generic evolutionary optimization continues to evaluate
Chromosomes directly through ``Evaluation``.

The Chromosome local-optimization protocol
(``needs_local_optimization``, ``get_number_local_optimization_params``,
``get_local_optimization_params``, and ``set_local_optimization_params``) and
the ``needs_opt_list`` arguments to ``MultipleFloatChromosome`` and
``MultipleFloatChromosomeGenerator`` have been removed with no replacement.

Expression users should use ``ExplicitRegression``, ``ImplicitRegression``, or
``CustomRegression`` to select an Expression fitting policy. Use
``ScipyFitter`` for configurable SciPy fitting. For Evidence estimation, use
``SmcEvidenceEstimator`` and install the optional ``evidence`` dependency.

``VectorBasedFunction``, ``GradientMixin``, and ``VectorGradientMixin`` have
been removed. Implement custom objectives by subclassing ``FitnessFunction``
and returning a scalar lower-is-better fitness value. Expression
``loss(..., "laplace_nmll")`` remains available for Laplace normalized marginal
log-likelihood.

Loss and serialization
----------------------

Evolution minimizes **loss**. Expression ``score`` is higher-is-better, while
``loss`` is lower-is-better. Existing AGraph/Equation instances and checkpoints
cannot be loaded by this version; there is no checkpoint migration path.

Checkpoints
-----------

Checkpoints are data-only NumPy ``.npz`` files instead of pickle files.  They
store the evolutionary state (populations, hall of fame, fitness values, ages,
convergence bookkeeping, evaluation counts and EA diagnostics) but no code,
custom callables, training data or random number generator state.  They are
read with ``allow_pickle=False``, so loading does not unpickle data from the
file.  Restored arrays and AGraph command stacks are validated before use, but
treat checkpoints from untrusted sources with care: for example, a crafted file
can still require large amounts of memory to read.

Restoring a checkpoint requires rebuilding the optimizer in your own script
(fitness function, generators, evolutionary algorithm, island, archipelago)
and then loading the state into it:

.. code-block:: python

    archipelago = build_archipelago()  # same configuration as the original run
    archipelago.load_from_file("checkpoint_100.npz")
    archipelago.evolve_until_convergence(...)

``load_evolutionary_optimizer_from_file`` and
``load_parallel_archipelago_from_file`` have been removed; use the optimizer's
``load_from_file`` method (called on every MPI process for
``ParallelArchipelago``).  Checkpoint files written by ``evolve_until_convergence``
now end in ``.npz``.  Compatible configuration differences (e.g., population
size) issue a ``CheckpointWarning``; incompatible ones (e.g., a different
number of islands in a ``SerialArchipelago`` or a different chromosome type)
raise a ``CheckpointError``.  AGraph checkpoints can be restored with either
the Python or the C++ backend, whichever wrote them.  Restoring AGraph
individuals that reference input variables requires an input dimension from
the rebuilt optimizer itself, never from the checkpoint: the
``component_generator`` of an ``AGraphGenerator`` and/or the ``X`` of a
regression fitness function (``ExplicitRegression``, ``ImplicitRegression`` or
custom regression), using the smaller when both are available.  With a custom
generator and a fitness function that exposes neither, such individuals are
rejected with a ``CheckpointError``.  Pickle-based checkpoints from
earlier versions are rejected.

When a ``ParallelArchipelago`` checkpoint is restored with a different number
of MPI processes, the existing behavior is kept: islands are reused cyclically
(more processes) or the extra islands are dropped (fewer processes), and a
``CheckpointWarning`` is issued.

Backends
--------

``AGraphExpression`` uses the C++ backend when available and otherwise uses the
pure-Python backend. Select a backend explicitly with
``bingo.expressions.agraph.set_backend("python")`` or ``set_backend("cpp")``.
