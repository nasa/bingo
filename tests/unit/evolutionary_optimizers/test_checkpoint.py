# Ignoring some linting rules in tests
# pylint: disable=redefined-outer-name
# pylint: disable=missing-docstring
# pylint: disable=protected-access
import json
import os
import pickle
import warnings

import numpy as np
import pytest

import bingo.expressions.agraph as agraph
from bingo.chromosomes.multiple_floats import MultipleFloatChromosomeGenerator
from bingo.chromosomes.multiple_values import (
    MultipleValueChromosomeGenerator,
    SinglePointCrossover,
    SinglePointMutation,
)
from bingo.evaluation.evaluation import Evaluation
from bingo.evaluation.fitness_function import FitnessFunction
from bingo.evolutionary_algorithms.age_fitness import AgeFitnessEA
from bingo.evolutionary_algorithms.mu_plus_lambda import MuPlusLambda
from bingo.evolutionary_optimizers.checkpoint import (
    CheckpointError,
    CheckpointWarning,
    pack_individuals,
    read_checkpoint,
    unpack_individuals,
    write_checkpoint,
)
from bingo.evolutionary_optimizers.fitness_predictor_island import (
    FitnessPredictorIsland,
)
from bingo.evolutionary_optimizers.island import Island
from bingo.evolutionary_optimizers.serial_archipelago import SerialArchipelago
from bingo.expressions import (
    AGraphCrossover,
    AGraphGenerator,
    AGraphMutation,
    ComponentGenerator,
)
from bingo.expressions.agraph.evolvable import EvolvableExpression
from bingo.selection.tournament import Tournament
from bingo.stats.hall_of_fame import HallOfFame
from bingo.stats.pareto_front import ParetoFront
from bingo.symbolic_regression import ExplicitRegression

# pylint: disable-next=protected-access
CPP_AVAILABLE = agraph._CPP_AVAILABLE
BACKENDS = ["python", pytest.param("cpp", marks=pytest.mark.skipif(
    not CPP_AVAILABLE, reason="C++ AGraph backend unavailable"))]


@pytest.fixture(autouse=True)
def restore_backend():
    yield
    agraph.set_backend("auto")


# --------------------------------------------------------------------------- #
#  Builders                                                                    #
# --------------------------------------------------------------------------- #

class SumFitness(FitnessFunction):
    def __call__(self, individual):
        self.eval_count += 1
        return float(np.sum(individual.values))


class DistanceToAverage(FitnessFunction):
    def __call__(self, individual):
        self.eval_count += 1
        return np.linalg.norm(np.asarray(individual.values)
                              - np.mean(self.training_data))


def make_island(population_size=20, hall_of_fame=None, float_values=False,
                fitness=None):
    generator_class = MultipleFloatChromosomeGenerator if float_values \
        else MultipleValueChromosomeGenerator
    generator = generator_class(np.random.random, 8)
    evaluation = Evaluation(SumFitness() if fitness is None else fitness)
    ea = MuPlusLambda(evaluation, Tournament(4), SinglePointCrossover(),
                      SinglePointMutation(np.random.random), 0.4, 0.4, 20)
    return Island(ea, generator, population_size, hall_of_fame=hall_of_fame)


def make_fp_island():
    training_data = np.linspace(0.1, 1, 200)
    evaluation = Evaluation(DistanceToAverage(training_data))
    ea = MuPlusLambda(evaluation, Tournament(2), SinglePointCrossover(),
                      SinglePointMutation(np.random.random), 0.0, 1.0, 40)
    generator = MultipleValueChromosomeGenerator(np.random.random, 10)
    return FitnessPredictorIsland(
        ea, generator, 40, predictor_population_size=4,
        trainer_population_size=4, predictor_size_ratio=0.1,
        predictor_computation_ratio=0.4, trainer_update_frequency=4,
        predictor_update_frequency=5, hall_of_fame=HallOfFame(5))


def make_agraph_archipelago(backend, seed, num_islands=2, hof_size=5):
    agraph.set_backend(backend)
    x = np.linspace(-3, 3, 40).reshape(-1, 1)
    y = x**2 + 3.5 * x**3 + 1.3
    component_generator = ComponentGenerator(1, random_state=seed)
    for operator in ("+", "-", "*", "sin"):
        component_generator.add_operator(operator)
    generator = AGraphGenerator(10, 10, component_generator,
                                variables=["t"], random_state=seed)
    ea = AgeFitnessEA(Evaluation(ExplicitRegression(x, y)), generator,
                      AGraphCrossover(10, 10, random_state=seed),
                      AGraphMutation(component_generator, random_state=seed),
                      0.4, 0.4, 20)
    return SerialArchipelago(Island(ea, generator, 20),
                             num_islands=num_islands,
                             hall_of_fame=HallOfFame(hof_size))


# --------------------------------------------------------------------------- #
#  State snapshots                                                             #
# --------------------------------------------------------------------------- #

def _num(value):
    if value is None:
        return None
    value = float(value)
    return "nan" if np.isnan(value) else value


def individual_state(indv):
    if isinstance(indv, EvolvableExpression):
        expr = indv.expression
        genome = (tuple(map(tuple, np.asarray(expr.raw_command_array))),
                  tuple(expr.raw_constants), tuple(expr.raw_integers),
                  tuple(_num(c) for c in expr.constants), expr.is_fitted,
                  expr.variables, expr.simplification,
                  expr.propagate_constants)
    else:
        genome = tuple(indv.values)
    return (type(indv).__name__, genome, _num(indv.fitness),
            indv.genetic_age, indv.fit_set)


def hof_state(hof):
    if hof is None:
        return None
    return ([individual_state(i) for i in hof], [_num(k) for k in hof._keys])


def island_state(island):
    return (island.generational_age, island._fitness_improvement_age,
            _num(island._best_fitness), island.get_fitness_evaluation_count(),
            list(island.get_ea_diagnostic_info().get_log_stats()),
            [individual_state(i) for i in island.population],
            hof_state(island.hall_of_fame))


def archipelago_state(archipelago):
    return (archipelago.generational_age,
            archipelago._fitness_improvement_age,
            _num(archipelago._best_fitness),
            hof_state(archipelago.hall_of_fame),
            [island_state(i) for i in archipelago.islands])


def fp_island_state(island):
    pred_fit = island._predictor_fitness_function
    return (island_state(island),
            island_state(island._predictor_island),
            [individual_state(t) for t in pred_fit._trainers],
            [_num(f) for f in pred_fit._true_fitness_for_trainers],
            pred_fit._next_trainer_to_update, pred_fit.point_eval_count,
            tuple(island._fitness_function.training_data),
            hof_state(island._hof_w_predicted_fitness))


@pytest.fixture
def checkpoint_file(tmp_path):
    return str(tmp_path / "checkpoint.npz")


# --------------------------------------------------------------------------- #
#  Complete state preservation and continued evolution                         #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("float_values", [False, True])
def test_island_state_is_restored_and_evolution_continues_identically(
        checkpoint_file, float_values):
    np.random.seed(0)
    island = make_island(hall_of_fame=HallOfFame(4), float_values=float_values)
    island.evolve_until_convergence(6, -np.inf, convergence_check_frequency=2)
    island.dump_to_file(checkpoint_file)

    np.random.seed(1)
    restored = make_island(population_size=13, hall_of_fame=HallOfFame(4),
                           float_values=float_values)
    with pytest.warns(CheckpointWarning, match="population size"):
        restored.load_from_file(checkpoint_file)
    assert island_state(restored) == island_state(island)

    np.random.seed(2)
    island.evolve_until_convergence(4, -np.inf, stagnation_generations=3)
    np.random.seed(2)
    restored.evolve_until_convergence(4, -np.inf, stagnation_generations=3)
    assert island_state(restored) == island_state(island)


def test_fitness_predictor_island_state_is_restored(checkpoint_file):
    np.random.seed(3)
    island = make_fp_island()
    island.evolve(7)
    island.dump_to_file(checkpoint_file)

    np.random.seed(4)
    restored = make_fp_island()
    restored.load_from_file(checkpoint_file)
    assert fp_island_state(restored) == fp_island_state(island)

    np.random.seed(5)
    island.evolve(11)
    np.random.seed(5)
    restored.evolve(11)
    assert fp_island_state(restored) == fp_island_state(island)


@pytest.mark.parametrize("load_backend", BACKENDS)
@pytest.mark.parametrize("save_backend", BACKENDS)
def test_agraph_archipelago_restores_across_backends(
        checkpoint_file, save_backend, load_backend):
    np.random.seed(6)
    archipelago = make_agraph_archipelago(save_backend, seed=7)
    archipelago.evolve_until_convergence(4, -np.inf,
                                         convergence_check_frequency=2)
    archipelago.dump_to_file(checkpoint_file)
    expected = archipelago_state(archipelago)
    assert any(not i.expression.is_fitted or i.expression.constants
               for isl in archipelago.islands for i in isl.population)

    restored = make_agraph_archipelago(load_backend, seed=99)
    restored.load_from_file(checkpoint_file)
    assert archipelago_state(restored) == expected
    restored_class = type(restored.islands[0].population[0].expression)
    assert restored_class is agraph.get_expression_class()

    restored.evolve(2)
    assert restored.generational_age == expected[0] + 2
    # migration re-evaluates individuals; backends may differ in the last ulp
    assert restored.get_best_fitness() <= expected[2] * (1 + 1e-12)


@pytest.mark.parametrize("load_backend", BACKENDS)
@pytest.mark.parametrize("save_backend", BACKENDS)
def test_agraph_individual_details_survive_backend_change(
        save_backend, load_backend):
    agraph.set_backend(save_backend)
    cls = agraph.get_expression_class()
    fitted = cls("2.5*X0 + sin(3.0*X0)", simplification="reduce")
    x = np.linspace(-1, 1, 20).reshape(-1, 1)
    fitted.fit(x, 1.7 * x[:, 0] + np.sin(2.2 * x[:, 0]))
    unfitted = cls("v**3 + 2.0", variables=["v"], propagate_constants=True)
    with_integers = cls("X0**2 + 4*X0")
    no_constants = cls("X0 * X0")
    individuals = [EvolvableExpression(e, genetic_age=i, fitness=f)
                   for i, (e, f) in enumerate([(fitted, 0.25),
                                               (unfitted, np.nan),
                                               (with_integers, 1.0),
                                               (no_constants, None)])]
    individuals[3].fit_set = False
    metadata, arrays = pack_individuals(individuals, "test")
    assert all(not a.dtype.hasobject for a in arrays.values())
    assert arrays["test.has_simplified_constants"].tolist() == \
        [True, False, False, False]
    assert arrays["test.integers"].size > 0

    agraph.set_backend(load_backend)
    template = EvolvableExpression(agraph.get_expression_class()("X0"))
    restored = unpack_individuals(json.loads(json.dumps(metadata)), arrays,
                                  "test", template, input_dimension=1)
    assert [individual_state(i) for i in restored] == \
        [individual_state(i) for i in individuals]
    for original, copy in zip(individuals, restored):
        np.testing.assert_array_equal(copy.predict(x), original.predict(x))


# --------------------------------------------------------------------------- #
#  Hall of fame                                                                #
# --------------------------------------------------------------------------- #

def test_hall_of_fame_order_keys_and_ties_are_preserved(checkpoint_file):
    np.random.seed(8)
    island = make_island(hall_of_fame=HallOfFame(
        6, key_function=lambda indv: -indv.fitness))
    island.evaluate_population()
    island.hall_of_fame.update(island.population)
    tie = island.hall_of_fame[0].copy()
    tie.values = [7.0] * 8
    island.hall_of_fame.insert(tie)
    island.dump_to_file(checkpoint_file)

    restored = make_island(hall_of_fame=HallOfFame(
        6, key_function=lambda indv: -indv.fitness))
    restored.load_from_file(checkpoint_file)
    members, keys = hof_state(island.hall_of_fame)
    assert len(island.hall_of_fame) == 7
    assert hof_state(restored.hall_of_fame) == (members[:6], keys[:6])


def test_pareto_front_is_preserved(checkpoint_file):
    np.random.seed(9)
    island = make_island(hall_of_fame=ParetoFront(
        secondary_key=lambda indv: indv.values[0]))
    island.evolve(3)
    island.dump_to_file(checkpoint_file)

    restored = make_island(hall_of_fame=ParetoFront(
        secondary_key=lambda indv: indv.values[0]))
    restored.load_from_file(checkpoint_file)
    assert hof_state(restored.hall_of_fame) == hof_state(island.hall_of_fame)


def test_smaller_hall_of_fame_warns_and_keeps_best(checkpoint_file):
    np.random.seed(10)
    island = make_island(hall_of_fame=HallOfFame(5))
    island.evolve(3)
    island.dump_to_file(checkpoint_file)

    restored = make_island(hall_of_fame=HallOfFame(2))
    with pytest.warns(CheckpointWarning, match="hall of fame size"):
        restored.load_from_file(checkpoint_file)
    assert hof_state(restored.hall_of_fame)[0] == \
        hof_state(island.hall_of_fame)[0][:2]


def test_missing_hall_of_fame_warns(checkpoint_file):
    island = make_island(hall_of_fame=HallOfFame(5))
    island.evolve(1)
    island.dump_to_file(checkpoint_file)
    with pytest.warns(CheckpointWarning, match="hall of fame"):
        make_island().load_from_file(checkpoint_file)


# --------------------------------------------------------------------------- #
#  Configuration mismatches                                                    #
# --------------------------------------------------------------------------- #

def test_different_fitness_function_warns(checkpoint_file):
    make_island().dump_to_file(checkpoint_file)
    restored = make_island(fitness=DistanceToAverage(np.ones(3)))
    with pytest.warns(CheckpointWarning, match="fitness function"):
        restored.load_from_file(checkpoint_file)


def test_different_number_of_islands_is_an_error(checkpoint_file):
    SerialArchipelago(make_island(), num_islands=2).dump_to_file(checkpoint_file)
    restored = SerialArchipelago(make_island(), num_islands=4)
    with pytest.raises(CheckpointError, match="number of islands"):
        restored.load_from_file(checkpoint_file)


def test_different_optimizer_type_is_an_error(checkpoint_file):
    make_island().dump_to_file(checkpoint_file)
    with pytest.raises(CheckpointError, match="optimizer type"):
        SerialArchipelago(make_island()).load_from_file(checkpoint_file)


def test_different_chromosome_type_is_an_error(checkpoint_file):
    make_island().dump_to_file(checkpoint_file)
    with pytest.raises(CheckpointError, match="chromosome type"):
        make_island(float_values=True).load_from_file(checkpoint_file)


def test_different_training_data_size_is_an_error(checkpoint_file):
    np.random.seed(11)
    make_fp_island().dump_to_file(checkpoint_file)
    np.random.seed(11)
    restored = make_fp_island()
    restored._full_data_size = 150
    with pytest.raises(CheckpointError, match="training data size"):
        restored.load_from_file(checkpoint_file)


def test_different_variation_types_are_an_error(checkpoint_file):
    island = make_island()
    island._ea.diagnostics._mutation_types = ["other"]
    island._ea.diagnostics._mutation_stats = np.zeros((1, 3), dtype=int)
    island._ea.diagnostics._cross_mut_stats = np.zeros((0, 3), dtype=int)
    island.dump_to_file(checkpoint_file)
    with pytest.raises(CheckpointError, match="mutation types"):
        make_island().load_from_file(checkpoint_file)


def test_unsupported_chromosome_type_cannot_be_saved(checkpoint_file):
    class OtherChromosome(EvolvableExpression):
        pass

    island = make_island()
    island.population[0] = OtherChromosome(agraph.get_expression_class()("X0"))
    with pytest.raises(TypeError, match="does not support chromosome type"):
        island.dump_to_file(checkpoint_file)


def test_non_scalar_fitness_cannot_be_saved(checkpoint_file):
    island = make_island()
    island.population[0].fitness = (1.0, 2.0)
    with pytest.raises(TypeError, match="scalar numeric fitness"):
        island.dump_to_file(checkpoint_file)


# --------------------------------------------------------------------------- #
#  Untrusted and malformed files                                               #
# --------------------------------------------------------------------------- #

class _Payload:
    marker = None

    def __reduce__(self):
        return (open, (self.marker, "w"))


def test_legacy_pickle_is_rejected_without_being_executed(tmp_path):
    marker = tmp_path / "pickle_payload_ran"
    _Payload.marker = str(marker)
    legacy = tmp_path / "legacy_checkpoint.pkl"
    legacy.write_bytes(pickle.dumps(_Payload()))

    with pytest.raises(CheckpointError, match="Pickle-based checkpoints"):
        make_island().load_from_file(str(legacy))
    assert not marker.exists()


def test_object_arrays_are_rejected(tmp_path):
    malicious = tmp_path / "object_array.npz"
    _Payload.marker = str(tmp_path / "object_payload_ran")
    np.savez(malicious, metadata=np.array("{}"),
             payload=np.array([_Payload()], dtype=object))
    with pytest.raises(CheckpointError, match="[Oo]bject array"):
        read_checkpoint(str(malicious))
    assert not (tmp_path / "object_payload_ran").exists()


def test_writer_refuses_object_arrays(checkpoint_file):
    with pytest.raises(TypeError, match="object dtype"):
        write_checkpoint(checkpoint_file, {},
                         {"x": np.array([None], dtype=object)})


def test_checkpoint_is_written_to_the_exact_file_name(tmp_path):
    file_name = str(tmp_path / "checkpoint.data")
    make_island().dump_to_file(file_name)
    assert os.path.isfile(file_name)
    make_island().load_from_file(file_name)


def _rewrite(file_name, edit_metadata=None, edit_arrays=None):
    with np.load(file_name, allow_pickle=False) as npz_file:
        arrays = {key: npz_file[key] for key in npz_file.files}
    metadata = json.loads(str(arrays.pop("metadata")[()]))
    if edit_metadata is not None:
        edit_metadata(metadata)
    if edit_arrays is not None:
        edit_arrays(arrays)
    with open(file_name, "wb") as npz_file:
        np.savez(npz_file, metadata=np.array(json.dumps(metadata)), **arrays)


@pytest.mark.parametrize("edit_metadata, message", [
    (lambda m: m.update(version=2), "format version"),
    (lambda m: m.update(format="other"), "not a bingo checkpoint"),
    (lambda m: m.pop("state"), "missing 'state'"),
    (lambda m: m["state"].update(generational_age="3"), "invalid value"),
    (lambda m: m["state"]["population"].update(count=-1), "invalid value"),
])
def test_malformed_metadata_is_rejected(checkpoint_file, edit_metadata,
                                        message):
    make_island().dump_to_file(checkpoint_file)
    _rewrite(checkpoint_file, edit_metadata=edit_metadata)
    with pytest.raises(CheckpointError, match=message):
        make_island().load_from_file(checkpoint_file)


def _set(key, value):
    return lambda arrays: arrays.__setitem__(key, value)


def _drop(key):
    return lambda arrays: arrays.pop(key)


POP = "optimizer.population."


@pytest.mark.parametrize("edit_arrays, message", [
    (_drop(POP + "values"), "missing array"),
    (_set(POP + "fitness", np.zeros(20, dtype=int)), "invalid dtype"),
    (_set(POP + "genetic_age", np.zeros(3, dtype=int)), "shape"),
    (_set(POP + "value_offsets", np.arange(21) * 9), "offsets"),
    (_set(POP + "value_offsets", np.r_[0, np.arange(20) * 8][::-1]), "offsets"),
    (_set("optimizer.diagnostics.mutation_stats", np.zeros((5, 3))),
     "invalid dtype|shape"),
])
def test_malformed_arrays_are_rejected(checkpoint_file, edit_arrays, message):
    make_island().dump_to_file(checkpoint_file)
    _rewrite(checkpoint_file, edit_arrays=edit_arrays)
    with pytest.raises(CheckpointError, match=message):
        make_island().load_from_file(checkpoint_file)


def test_truncated_file_is_rejected(checkpoint_file):
    make_island().dump_to_file(checkpoint_file)
    with open(checkpoint_file, "rb") as file:
        contents = file.read()
    with open(checkpoint_file, "wb") as file:
        file.write(contents[:len(contents) // 2])
    with pytest.raises(CheckpointError):
        make_island().load_from_file(checkpoint_file)


def test_invalid_metadata_json_is_rejected(checkpoint_file):
    with open(checkpoint_file, "wb") as file:
        np.savez(file, metadata=np.array("{not json"))
    with pytest.raises(CheckpointError, match="not valid JSON"):
        read_checkpoint(checkpoint_file)


AG = "optimizer.island0.population."


def _corrupt_command(column, value):
    def edit(arrays):
        commands = arrays[AG + "commands"].copy()
        commands[-1, column] = value
        arrays[AG + "commands"] = commands
    return edit


@pytest.mark.parametrize("load_backend", BACKENDS)
@pytest.mark.parametrize("edit_arrays, message", [
    (_corrupt_command(0, 200), "unknown operator"),
    (_corrupt_command(1, 255), "later or missing row"),
    (_set(AG + "commands", np.zeros((200, 3), dtype=np.int64)),
     "invalid dtype"),
    (_set(AG + "constants", np.zeros(0)), "offsets"),
    (_set(AG + "simplification", np.full(20, 9, dtype=np.uint8)),
     "simplification"),
    (_set(AG + "variable_index", np.full(20, 4)), "variable_index"),
])
def test_malformed_agraphs_are_rejected_before_restoring(
        checkpoint_file, load_backend, edit_arrays, message):
    np.random.seed(12)
    make_agraph_archipelago("python", seed=7, num_islands=1).dump_to_file(
        checkpoint_file)
    _rewrite(checkpoint_file, edit_arrays=edit_arrays)
    restored = make_agraph_archipelago(load_backend, seed=8, num_islands=1)
    with pytest.raises(CheckpointError, match=message):
        restored.load_from_file(checkpoint_file)


@pytest.mark.parametrize("operator, message", [(1, "missing constant"),
                                               (2, "missing integer")])
def test_terminal_references_are_validated(operator, message):
    agraph.set_backend("python")
    individual = EvolvableExpression(agraph.get_expression_class()("X0 + X0"))
    metadata, arrays = pack_individuals([individual], "p")
    arrays["p.commands"] = np.array([[operator, 3, 3]], dtype=np.uint8)
    arrays["p.command_offsets"] = np.array([0, 1])
    with pytest.raises(CheckpointError, match=message):
        unpack_individuals(metadata, arrays, "p", individual, input_dimension=1)


# --------------------------------------------------------------------------- #
#  Checkpoint rotation                                                         #
# --------------------------------------------------------------------------- #

def test_rotated_checkpoints_are_loadable(tmp_path):
    base = str(tmp_path / "rotating")
    np.random.seed(13)
    island = make_island()
    island.evolve_until_convergence(5, -np.inf, checkpoint_base_name=base,
                                    num_checkpoints=2)
    remaining = sorted(os.listdir(tmp_path))
    assert remaining == ["rotating_4.npz", "rotating_5.npz"]
    restored = make_island()
    restored.load_from_file(f"{base}_5.npz")
    assert island_state(restored) == island_state(island)


# --------------------------------------------------------------------------- #
#  Audit regressions                                                           #
# --------------------------------------------------------------------------- #

def _set_first_command(command):
    def edit(arrays):
        commands = arrays[AG + "commands"].copy()
        commands[0] = command
        arrays[AG + "commands"] = commands
    return edit


@pytest.mark.parametrize("load_backend", BACKENDS)
def test_variables_beyond_input_dimension_are_rejected(checkpoint_file,
                                                       load_backend):
    np.random.seed(14)
    make_agraph_archipelago("python", seed=7, num_islands=1).dump_to_file(
        checkpoint_file)
    _rewrite(checkpoint_file, edit_arrays=_set_first_command([0, 200, 200]))
    restored = make_agraph_archipelago(load_backend, seed=8, num_islands=1)
    with pytest.raises(CheckpointError, match="input variable"):
        restored.load_from_file(checkpoint_file)


class _CustomGenerator:
    """A user generator without a component generator"""
    def __init__(self, generator):
        self._generator = generator

    def __call__(self):
        return self._generator()


@pytest.mark.parametrize("load_backend", BACKENDS)
def test_variables_need_input_dimension_from_optimizer(checkpoint_file,
                                                       load_backend):
    np.random.seed(19)
    make_agraph_archipelago("python", seed=7, num_islands=1).dump_to_file(
        checkpoint_file)

    def widen_schema(metadata):
        population = metadata["state"]["islands"][0]["population"]
        population["variable_schemas"] = [[f"v{i}" for i in range(256)]]

    _rewrite(checkpoint_file, edit_metadata=widen_schema,
             edit_arrays=_set_first_command([0, 200, 200]))
    restored = make_agraph_archipelago(load_backend, seed=8, num_islands=1)
    island = restored.islands[0]
    island._generator = _CustomGenerator(island._generator)
    # the regression fitness function's X (1 column) bounds the variables
    with pytest.raises(CheckpointError, match="beyond the current optimizer"):
        restored.load_from_file(checkpoint_file)

    island._ea.evaluation.fitness_function = DistanceToAverage(np.ones(3))
    with pytest.warns(CheckpointWarning, match="fitness function"), \
            pytest.raises(CheckpointError, match="input dimension could not"):
        restored.load_from_file(checkpoint_file)


def test_variables_beyond_variable_schema_are_rejected():
    agraph.set_backend("python")
    individual = EvolvableExpression(agraph.get_expression_class()(
        "v + v", variables=["v"]))
    metadata, arrays = pack_individuals([individual], "p")
    arrays["p.commands"] = np.array([[0, 1, 1]], dtype=np.uint8)
    arrays["p.command_offsets"] = np.array([0, 1])
    with pytest.raises(CheckpointError, match="input variable"):
        unpack_individuals(metadata, arrays, "p", individual, input_dimension=1)


I32, I64 = np.iinfo(np.int32), np.iinfo(np.int64)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("value, dtype, valid", [
    (I32.min, np.int64, True), (I32.max, np.int64, True),
    (I32.min - 1, np.int64, False), (I32.max + 1, np.int64, False),
    (I64.min, np.int64, False), (I64.max, np.int64, False),
    (np.iinfo(np.uint64).max, np.uint64, False),
])
def test_integer_bounds(backend, value, dtype, valid):
    agraph.set_backend(backend)
    individual = EvolvableExpression(agraph.get_expression_class()(
        "X0**2 + 4*X0"))
    metadata, arrays = pack_individuals([individual], "p")
    integers = arrays["p.integers"].astype(dtype)
    integers[0] = value
    arrays["p.integers"] = integers
    if valid:
        restored = unpack_individuals(metadata, arrays, "p", individual,
                                      input_dimension=1)[0]
        assert restored.expression.raw_integers[0] == value
    else:
        with pytest.raises(CheckpointError, match="out of range"):
            unpack_individuals(metadata, arrays, "p", individual, input_dimension=1)


@pytest.mark.parametrize("edit_arrays", [
    _set(POP + "genetic_age", np.full(20, np.iinfo(np.uint64).max,
                                      dtype=np.uint64)),
    _set(POP + "genetic_age", np.full(20, -1)),
    _set("optimizer.diagnostics.mutation_stats",
         np.full((1, 3), np.iinfo(np.uint64).max, dtype=np.uint64)),
    _set(POP + "value_offsets",
         np.r_[0, np.full(20, np.iinfo(np.uint64).max)].astype(np.uint64)),
])
def test_unsigned_and_negative_overflow_is_rejected(checkpoint_file,
                                                    edit_arrays):
    make_island().dump_to_file(checkpoint_file)
    _rewrite(checkpoint_file, edit_arrays=edit_arrays)
    with pytest.raises(CheckpointError, match="out of range|offsets"):
        make_island().load_from_file(checkpoint_file)


@pytest.mark.parametrize("key", ["generational_age", "fitness_improvement_age",
                                 "fitness_evaluation_count"])
def test_negative_counters_are_rejected(checkpoint_file, key):
    make_island().dump_to_file(checkpoint_file)
    _rewrite(checkpoint_file, edit_metadata=lambda m: m["state"].update(
        {key: -5}))
    with pytest.raises(CheckpointError, match="invalid value"):
        make_island().load_from_file(checkpoint_file)


def test_failed_load_leaves_archipelago_unchanged(checkpoint_file):
    np.random.seed(15)
    source = SerialArchipelago(make_island(hall_of_fame=HallOfFame(3)),
                               num_islands=2, hall_of_fame=HallOfFame(3))
    source.evolve(3)
    source.dump_to_file(checkpoint_file)
    _rewrite(checkpoint_file, edit_arrays=_drop(
        "optimizer.island1.population.values"))
    np.random.seed(16)
    target = SerialArchipelago(make_island(hall_of_fame=HallOfFame(3)),
                               num_islands=2, hall_of_fame=HallOfFame(3))
    target.evolve(1)
    before = archipelago_state(target)
    with pytest.raises(CheckpointError):
        target.load_from_file(checkpoint_file)
    assert archipelago_state(target) == before


def test_failed_load_leaves_fitness_predictor_island_unchanged(
        checkpoint_file):
    np.random.seed(17)
    make_fp_island().dump_to_file(checkpoint_file)
    _rewrite(checkpoint_file, edit_arrays=_drop(
        "optimizer.trainer_true_fitness"))
    np.random.seed(18)
    target = make_fp_island()
    target.evolve(2)
    before = fp_island_state(target)
    with pytest.raises(CheckpointError):
        target.load_from_file(checkpoint_file)
    assert fp_island_state(target) == before


def test_lossy_values_cannot_be_saved(checkpoint_file):
    island = make_island()
    island.population[0].values = [2**53 + 1, 0.5]
    with pytest.raises(TypeError, match="without loss"):
        island.dump_to_file(checkpoint_file)


def test_mixed_value_types_restore_equal_values(checkpoint_file):
    island = make_island()
    island.population[0].values = [1, True, 0, False, 3]
    island.population[1].values = [0.5, float("nan"), 2.0]
    island.dump_to_file(checkpoint_file)
    restored = make_island()
    restored.load_from_file(checkpoint_file)
    assert restored.population[0].values == [1, 1, 0, 0, 3]
    assert restored.population[1].values[0] == 0.5
    assert np.isnan(restored.population[1].values[1])


# --------------------------------------------------------------------------- #
#  PR #97 review regressions                                                   #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("load_backend", BACKENDS)
@pytest.mark.parametrize("save_backend", BACKENDS)
def test_constants_survive_clear_fit(save_backend, load_backend):
    agraph.set_backend(save_backend)
    expression = agraph.get_expression_class()("X0 + 1.0")
    expression.commit_fit([2.0])
    expression.clear_fit()
    original = EvolvableExpression(expression)
    metadata, arrays = pack_individuals([original], "p")

    agraph.set_backend(load_backend)
    template = EvolvableExpression(agraph.get_expression_class()("X0"))
    restored = unpack_individuals(metadata, arrays, "p", template,
                                  input_dimension=1)[0].expression
    x = np.linspace(-1, 1, 10).reshape(-1, 1)
    assert tuple(restored.constants) == (2.0,)
    assert restored.is_fitted == expression.is_fitted
    np.testing.assert_array_equal(restored.predict(x), expression.predict(x))
    y = 3.0 + x[:, 0]
    restored.fit(x, y)
    expression.fit(x, y)
    np.testing.assert_allclose(restored.constants, expression.constants)


@pytest.mark.parametrize("load_backend", BACKENDS)
@pytest.mark.parametrize("repeated_offset", [False, True])
def test_empty_command_stacks_are_rejected(load_backend, repeated_offset):
    agraph.set_backend(load_backend)
    individual = EvolvableExpression(agraph.get_expression_class()("X0 + 1.0"))
    individual.expression.commit_fit([2.0])
    metadata, arrays = pack_individuals([individual, individual.copy()], "p")
    first = int(arrays["p.command_offsets"][1])
    if repeated_offset:  # second individual empty inside a packed population
        arrays["p.commands"] = arrays["p.commands"][:first]
        arrays["p.command_offsets"] = np.array([0, first, first])
    else:
        arrays["p.commands"] = arrays["p.commands"][first:]
        arrays["p.command_offsets"] = np.array([0, 0, first])
    with pytest.raises(CheckpointError, match="empty command stack"):
        unpack_individuals(metadata, arrays, "p", individual, input_dimension=1)


def test_predictor_size_mismatch_is_an_error(checkpoint_file):
    np.random.seed(20)
    make_fp_island().dump_to_file(checkpoint_file)
    np.random.seed(20)
    target = make_fp_island()
    target._predictor_size = 30
    before = fp_island_state(target)
    with pytest.raises(CheckpointError, match="fitness predictor size"):
        target.load_from_file(checkpoint_file)
    assert fp_island_state(target) == before


PRED = "optimizer.predictor_island.population."


def _edit_predictors(edit):
    def apply(arrays):
        arrays[PRED + "values"] = edit(arrays[PRED + "values"].copy())
    return apply


def _set_value(index, value):
    def edit(values):
        values[index] = value
        return values
    return edit


@pytest.mark.parametrize("edit_arrays, message", [
    (_edit_predictors(_set_value(-1, 200)), "out of range"),
    (_edit_predictors(_set_value(5, -1)), "out of range"),
    (_edit_predictors(lambda v: v.astype(float)), "invalid dtype"),
    (_edit_predictors(lambda v: v.astype(bool)), "invalid dtype"),
    (lambda a: (a.__setitem__(PRED + "values", a[PRED + "values"][:-1]),
                a.__setitem__(PRED + "value_offsets",
                              np.r_[a[PRED + "value_offsets"][:-1],
                                    a[PRED + "value_offsets"][-1] - 1])),
     "shape|wrong length"),
])
def test_invalid_predictor_genomes_are_rejected(checkpoint_file, edit_arrays,
                                                message):
    np.random.seed(21)
    source = make_fp_island()
    source.evolve(2)
    source.dump_to_file(checkpoint_file)
    _rewrite(checkpoint_file, edit_arrays=edit_arrays)
    np.random.seed(22)
    target = make_fp_island()
    before = fp_island_state(target)
    with pytest.raises(CheckpointError, match=message):
        target.load_from_file(checkpoint_file)
    assert fp_island_state(target) == before


def test_hall_of_fame_keys_follow_rebuilt_key_function(checkpoint_file):
    np.random.seed(23)
    island = make_island(hall_of_fame=HallOfFame(5))
    island.evolve(4)
    island.dump_to_file(checkpoint_file)
    with np.load(checkpoint_file, allow_pickle=False) as npz_file:
        assert not any(key.endswith(".keys") for key in npz_file.files)

    restored = make_island(hall_of_fame=HallOfFame(
        3, key_function=lambda indv: -indv.fitness))
    with pytest.warns(CheckpointWarning, match="hall of fame size"):
        restored.load_from_file(checkpoint_file)
    hall_of_fame = restored.hall_of_fame
    expected = sorted(-indv.fitness for indv in island.hall_of_fame)[:3]
    assert hall_of_fame._keys == expected
    assert [-indv.fitness for indv in hall_of_fame] == expected
    assert len(hall_of_fame) == 3


def test_corrupted_archives_raise_checkpoint_error(tmp_path):
    file_name = str(tmp_path / "checkpoint.npz")
    make_island().dump_to_file(file_name)
    with open(file_name, "rb") as checkpoint:
        contents = bytearray(checkpoint.read())
    rng = np.random.default_rng(0)
    flipped = str(tmp_path / "flipped.npz")
    for _ in range(400):
        corrupted = bytearray(contents)
        position = int(rng.integers(4, len(corrupted)))
        corrupted[position] ^= 1 << int(rng.integers(8))
        with open(flipped, "wb") as checkpoint:
            checkpoint.write(corrupted)
        try:
            read_checkpoint(flipped)
        except CheckpointError:
            pass


def test_negative_count_fails_before_warning(checkpoint_file):
    make_island().dump_to_file(checkpoint_file)
    _rewrite(checkpoint_file, edit_metadata=lambda m: m["state"][
        "population"].update(count=-1))
    with warnings.catch_warnings():
        warnings.simplefilter("error", CheckpointWarning)
        with pytest.raises(CheckpointError, match="'count'"):
            make_island().load_from_file(checkpoint_file)


@pytest.mark.parametrize("load_backend", BACKENDS)
def test_custom_generator_restores_with_regression_input_dimension(
        checkpoint_file, load_backend):
    np.random.seed(24)
    source = make_agraph_archipelago("python", seed=7, num_islands=1)
    source.evolve(2)
    source.dump_to_file(checkpoint_file)
    restored = make_agraph_archipelago(load_backend, seed=8, num_islands=1)
    island = restored.islands[0]
    island._generator = _CustomGenerator(island._generator)
    restored.load_from_file(checkpoint_file)
    assert archipelago_state(restored) == archipelago_state(source)


def _drop_predictor_population(arrays):
    for key in [k for k in arrays if k.startswith(PRED)]:
        arrays.pop(key)


@pytest.mark.parametrize("edit_arrays, edit_metadata, message", [
    (lambda a: a.__setitem__("optimizer.active_predictor_values",
                             a["optimizer.active_predictor_values"][:3]),
     None, "active_predictor_values' has shape"),
    (lambda a: a.__setitem__("optimizer.active_predictor_values",
                             np.r_[a["optimizer.active_predictor_values"], 0]),
     None, "active_predictor_values' has shape"),
    (_drop_predictor_population,
     lambda m: m["state"]["predictor_island"]["population"].update(
         count=0, kind=None),
     "no fitness predictors"),
])
def test_inconsistent_predictor_state_is_rejected(checkpoint_file, edit_arrays,
                                                  edit_metadata, message):
    np.random.seed(25)
    source = make_fp_island()
    source.evolve(2)
    source.dump_to_file(checkpoint_file)
    _rewrite(checkpoint_file, edit_metadata=edit_metadata,
             edit_arrays=edit_arrays)
    np.random.seed(26)
    target = make_fp_island()
    target.evolve(1)
    before = fp_island_state(target)
    with pytest.raises(CheckpointError, match=message):
        target.load_from_file(checkpoint_file)
    assert fp_island_state(target) == before
