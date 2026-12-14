# Ignoring some linting rules in tests
# pylint: disable=redefined-outer-name
# pylint: disable=missing-docstring
from unittest.mock import Mock
import json
import os
import warnings

from mpi4py import MPI
import numpy as np

from mpitest_util import mpi_assert_true, mpi_assert_equal, \
    mpi_assert_mean_near, mpi_assert_exactly_n_false, run_t_in_module

from bingo.chromosomes.multiple_values import SinglePointCrossover, \
                                              SinglePointMutation, \
                                              MultipleValueChromosomeGenerator
from bingo.evolutionary_optimizers.island import Island
from bingo.evolutionary_algorithms.mu_plus_lambda import MuPlusLambda
from bingo.selection.tournament import Tournament
from bingo.evaluation.evaluation import Evaluation
from bingo.evolutionary_optimizers.parallel_archipelago \
    import ParallelArchipelago
from bingo.evolutionary_optimizers.checkpoint import CheckpointError, \
    CheckpointWarning
from bingo.stats.hall_of_fame import HallOfFame

POP_SIZE = 5
SELECTION_SIZE = 10
VALUE_LIST_SIZE = 10
OFFSPRING_SIZE = 20
ERROR_TOL = 10e-6

COMM = MPI.COMM_WORLD
COMM_RANK = COMM.Get_rank()
COMM_SIZE = COMM.Get_size()


class MultipleValueFitnessFunction():
    def __init__(self, training_data=None):
        self.eval_count = 0
        self.training_data = training_data

    def __call__(self, individual):
        fitness = np.count_nonzero(individual.values)
        self.eval_count += 1
        return fitness


class NumberGenerator:
    def __init__(self, num):
        self.num = num

    def __call__(self):
        return self.num


def evol_alg():
    crossover = SinglePointCrossover()
    mutation = SinglePointMutation(NumberGenerator(-1))
    selection = Tournament(SELECTION_SIZE)
    fitness = MultipleValueFitnessFunction()
    evaluator = Evaluation(fitness)
    return MuPlusLambda(evaluator, selection, crossover, mutation,
                        0.2, 0.4, OFFSPRING_SIZE)


def num_island(num, pop_size=POP_SIZE):
    generator = MultipleValueChromosomeGenerator(NumberGenerator(num),
                                                 VALUE_LIST_SIZE)
    return Island(evol_alg(), generator, pop_size)


def perfect_individual():
    generator = MultipleValueChromosomeGenerator(NumberGenerator(0),
                                                 VALUE_LIST_SIZE)
    return generator()


def test_best_individual_returned():
    island = num_island(COMM_RANK + 1)
    if COMM_RANK == 0:
        island.population += [perfect_individual()]
    archipelago = ParallelArchipelago(island)
    return mpi_assert_equal(archipelago.get_best_individual().fitness, 0)


def test_best_fitness_returned():
    island = num_island(COMM_RANK + 1)
    if COMM_RANK == 0:
        island.population += [perfect_individual()]
    archipelago = ParallelArchipelago(island)
    return mpi_assert_equal(archipelago.get_best_fitness(), 0)


def test_potential_hof_members():
    island_a = Mock(hall_of_fame=[COMM_RANK, COMM_RANK])
    archipelago = ParallelArchipelago(num_island(1))
    archipelago.island = island_a
    actual_members = archipelago._get_potential_hof_members()
    expected_memebers = [i for i in range(COMM_SIZE) for _ in range(2)]
    return mpi_assert_equal(actual_members, expected_memebers)


def test_island_migration_doesnt_chane_pop_size():
    island = num_island(COMM_RANK, pop_size=COMM_RANK + 2)
    archipelago = ParallelArchipelago(island)
    archipelago._coordinate_migration_between_islands()
    expected_pop = (COMM_SIZE * (COMM_SIZE - 1)) // 2 + (2 * COMM_SIZE)
    total_pop_after = COMM.allreduce(len(archipelago.island.population),
                                     MPI.SUM)
    return mpi_assert_equal(total_pop_after, expected_pop)


def test_island_migration():
    island = num_island(COMM_RANK)
    archipelago = ParallelArchipelago(island)
    archipelago._coordinate_migration_between_islands()

    native_individual_values = [COMM_RANK]*VALUE_LIST_SIZE
    non_native_indv_found = False
    for individual in archipelago.island.population:
        if individual.values != native_individual_values:
            non_native_indv_found = True
            break
    has_unpaired_island = COMM_SIZE % 2 == 1
    if has_unpaired_island:
        return mpi_assert_exactly_n_false(non_native_indv_found, 1)
    return mpi_assert_true(non_native_indv_found)


def test_blocking_fitness_eval_count():
    steps = 1
    island = num_island(COMM_RANK)
    archipelago = ParallelArchipelago(island, non_blocking=False)
    archipelago.evolve(steps)
    expected_evaluations = COMM_SIZE * (POP_SIZE + steps * OFFSPRING_SIZE)
    actual_evaluations = archipelago.get_fitness_evaluation_count()
    return mpi_assert_equal(actual_evaluations, expected_evaluations)


def test_non_blocking_evolution_default_sync_freq():
    steps = 200
    island = num_island(COMM_RANK)
    archipelago = ParallelArchipelago(island, non_blocking=True)
    archipelago.evolve(steps)
    island_age = archipelago.island.generational_age
    archipelago_age = archipelago.generational_age
    return mpi_assert_mean_near(island_age, archipelago_age, rel=0.1)


def test_non_blocking_evolution():
    steps = 200
    island = num_island(COMM_RANK)
    archipelago = ParallelArchipelago(island, sync_frequency=10,
                                       non_blocking=True)
    archipelago.evolve(steps)
    island_age = archipelago.island.generational_age
    archipelago_age = archipelago.generational_age
    return mpi_assert_mean_near(island_age, archipelago_age, rel=0.1)


def test_convergence():
    island = num_island(COMM_RANK)
    archipelago = ParallelArchipelago(island, sync_frequency=10,
                                       non_blocking=True)
    result = archipelago.evolve_until_convergence(max_generations=100,
                                                  fitness_threshold=0,
                                                  convergence_check_frequency=25
                                                  )
    return mpi_assert_true(result.success)


def _shared_file_name(base):
    return f"{base}_{COMM.bcast(os.getpid(), root=0)}.npz"


def _load_quietly(archipelago, file_name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CheckpointWarning)
        archipelago.load_from_file(file_name)


def test_dump_then_load_equal_procs():
    island = num_island(COMM_RANK)
    archipelago = ParallelArchipelago(island, sync_frequency=10,
                                       non_blocking=True)
    file_name = _shared_file_name("testing_pa_dump_and_load_eq")
    archipelago.dump_to_file(file_name)
    archipelago = ParallelArchipelago(num_island(COMM_SIZE + 5))
    with warnings.catch_warnings():
        warnings.simplefilter("error", CheckpointWarning)
        archipelago.load_from_file(file_name)
    COMM.barrier()
    if COMM_RANK == 0:
        os.remove(file_name)

    origin_proc = archipelago.island.population[0].values[0]
    return mpi_assert_equal(origin_proc, COMM_RANK)


def test_dump_then_load_more_procs():
    island = num_island(COMM_RANK)
    archipelago = ParallelArchipelago(island, sync_frequency=10,
                                       non_blocking=True)
    file_name = _shared_file_name("testing_pa_dump_and_load_gt")
    archipelago.dump_to_file(file_name)
    _reorder_checkpoint_islands(file_name, list(range(1, COMM_SIZE)))
    archipelago = ParallelArchipelago(num_island(COMM_SIZE + 5))
    _load_quietly(archipelago, file_name)
    COMM.barrier()
    if COMM_RANK == 0:
        os.remove(file_name)

    origin_proc = archipelago.island.population[0].values[0]
    expected_origin = COMM_RANK + 1
    if COMM_RANK == COMM_SIZE - 1:
        expected_origin = 1
    return mpi_assert_equal(origin_proc, expected_origin)


def test_dump_then_load_less_procs():
    island = num_island(COMM_RANK)
    archipelago = ParallelArchipelago(island, sync_frequency=10,
                                       non_blocking=True)
    file_name = _shared_file_name("testing_pa_dump_and_load_lt")
    archipelago.dump_to_file(file_name)
    _reorder_checkpoint_islands(file_name,
                                list(range(1, COMM_SIZE)) + [0, 1])
    archipelago = ParallelArchipelago(num_island(COMM_SIZE + 5))
    _load_quietly(archipelago, file_name)
    COMM.barrier()
    if COMM_RANK == 0:
        os.remove(file_name)

    origin_proc = archipelago.island.population[0].values[0]
    expected_origin = (COMM_RANK + 1) % COMM_SIZE
    return mpi_assert_equal(origin_proc, expected_origin)


def _reorder_checkpoint_islands(file_name, island_order):
    """Rewrite a checkpoint so that it holds the given original islands"""
    if COMM_RANK == 0:
        with np.load(file_name, allow_pickle=False) as npz_file:
            arrays = {key: npz_file[key] for key in npz_file.files}
        metadata = json.loads(str(arrays.pop("metadata")[()]))
        old_islands = metadata["state"]["islands"]
        metadata["state"]["islands"] = [old_islands[i] for i in island_order]
        new_arrays = {"metadata": np.array(json.dumps(metadata))}
        for key, value in arrays.items():
            if not key.startswith("optimizer.island"):
                new_arrays[key] = value
        for new_index, old_index in enumerate(island_order):
            old_prefix = f"optimizer.island{old_index}."
            for key, value in arrays.items():
                if key.startswith(old_prefix):
                    new_key = f"optimizer.island{new_index}." + \
                        key[len(old_prefix):]
                    new_arrays[new_key] = value
        with open(file_name, "wb") as npz_file:
            np.savez(npz_file, **new_arrays)
    COMM.barrier()


def test_dump_then_load_preserves_state():
    island = num_island(COMM_RANK, pop_size=COMM_RANK + 3)
    archipelago = ParallelArchipelago(island, hall_of_fame=HallOfFame(4),
                                       non_blocking=False)
    archipelago.evolve(3)
    archipelago.evolve_until_convergence(4, -1.0, convergence_check_frequency=2)
    file_name = _shared_file_name("testing_pa_full_state")
    archipelago.dump_to_file(file_name)
    expected = _parallel_state(archipelago)

    restored = ParallelArchipelago(num_island(COMM_RANK + 7),
                                   hall_of_fame=HallOfFame(4),
                                   non_blocking=False)
    _load_quietly(restored, file_name)
    actual = _parallel_state(restored)
    restored.evolve(2)
    continued = restored.generational_age == expected[0] + 2
    COMM.barrier()
    if COMM_RANK == 0:
        os.remove(file_name)
    return mpi_assert_true(actual == expected and continued)


def _parallel_state(archipelago):
    island = archipelago.island
    return (archipelago.generational_age,
            archipelago._fitness_improvement_age,
            archipelago._best_fitness,
            archipelago.get_fitness_evaluation_count(),
            list(archipelago.get_ea_diagnostic_info().get_log_stats()),
            island.generational_age,
            [(i.values, i.fitness, i.genetic_age, i.fit_set)
             for i in island.population],
            [(i.values, i.fitness) for i in island.hall_of_fame],
            [(i.values, i.fitness) for i in archipelago.hall_of_fame])


def test_load_rejects_pickle_on_all_procs():
    file_name = _shared_file_name("testing_pa_legacy")
    if COMM_RANK == 0:
        with open(file_name, "wb") as legacy_file:
            legacy_file.write(b"\x80\x05legacy pickle")
    COMM.barrier()
    archipelago = ParallelArchipelago(num_island(COMM_RANK))
    try:
        archipelago.load_from_file(file_name)
        raised = False
    except CheckpointError:
        raised = True
    COMM.barrier()
    if COMM_RANK == 0:
        os.remove(file_name)
    return mpi_assert_true(raised)


def test_save_failure_on_one_proc_raises_on_all_procs():
    archipelago = ParallelArchipelago(num_island(COMM_RANK),
                                       non_blocking=False)
    if COMM_RANK == COMM_SIZE - 1:
        archipelago.island.population[0].fitness = (1.0, 2.0)
    file_name = _shared_file_name("testing_pa_pack_failure")
    try:
        archipelago.dump_to_file(file_name)
        raised = False
    except (TypeError, CheckpointError):
        raised = True
    COMM.barrier()
    written = os.path.exists(file_name)
    return mpi_assert_true(raised and not written)


def test_root_write_failure_raises_on_all_procs():
    archipelago = ParallelArchipelago(num_island(COMM_RANK),
                                       non_blocking=False)
    try:
        archipelago.dump_to_file("/nonexistent_bingo_dir/checkpoint.npz")
        raised = False
    except (OSError, CheckpointError):
        raised = True
    return mpi_assert_true(raised)


def test_failed_load_leaves_all_procs_unchanged():
    archipelago = ParallelArchipelago(num_island(COMM_RANK),
                                       hall_of_fame=HallOfFame(4),
                                       non_blocking=False)
    archipelago.evolve(2)
    file_name = _shared_file_name("testing_pa_corrupt_island")
    archipelago.dump_to_file(file_name)
    if COMM_RANK == 0:
        with np.load(file_name, allow_pickle=False) as npz_file:
            arrays = {key: npz_file[key] for key in npz_file.files}
        last = f"optimizer.island{COMM_SIZE - 1}.population.values"
        arrays.pop(last)
        with open(file_name, "wb") as npz_file:
            np.savez(npz_file, **arrays)
    COMM.barrier()
    target = ParallelArchipelago(num_island(COMM_RANK + 3),
                                 hall_of_fame=HallOfFame(4),
                                 non_blocking=False)
    target.evolve(1)
    before = _parallel_state(target)
    try:
        target.load_from_file(file_name)
        raised = False
    except CheckpointError:
        raised = True
    unchanged = _parallel_state(target) == before
    COMM.barrier()
    if COMM_RANK == 0:
        os.remove(file_name)
    return mpi_assert_true(raised and unchanged)


def test_sync_frequency_is_preserved():
    archipelago = ParallelArchipelago(num_island(COMM_RANK),
                                       sync_frequency=10, non_blocking=True)
    archipelago.evolve(3)
    file_name = _shared_file_name("testing_pa_sync_frequency")
    archipelago.dump_to_file(file_name)
    restored = ParallelArchipelago(num_island(COMM_RANK), sync_frequency=10,
                                   non_blocking=True)
    _load_quietly(restored, file_name)
    COMM.barrier()
    if COMM_RANK == 0:
        os.remove(file_name)
    return mpi_assert_equal(restored._sync_frequency,
                            archipelago._sync_frequency)


def test_stale_checkpoint_removal():
    island = num_island(COMM_RANK)
    archipelago = ParallelArchipelago(island, non_blocking=False)
    archipelago.evolve_until_convergence(3, -1.0, num_checkpoints=1,
                                         checkpoint_base_name="stale_check")
    COMM.barrier()
    correct_files = [not os.path.isfile("stale_check_0.npz"),
                     not os.path.isfile("stale_check_1.npz"),
                     not os.path.isfile("stale_check_2.npz"),
                     os.path.isfile("stale_check_3.npz")]
    COMM.barrier()
    if COMM_RANK == 0:
        os.remove("stale_check_3.npz")
    return mpi_assert_true(all(correct_files))


if __name__ == "__main__":
    run_t_in_module(__name__)
