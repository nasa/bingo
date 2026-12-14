"""An Island implementation using fitness predictors

The primary goal of this island is to be more computationally efficient than
the simple Island in cases where lots of TrainingData is needed for fitness
evaluation.  Fitness predictors use a subset of that training data to make a
prediction of what fitness would be using the whole data set.

The fitness predictors are evolved concurrently with the main island population
so that their predictive power is growing as the population becomes more fit.
A full description of the method can be found in the works of Schmidt and
Lipson [1]_.

.. [1] Schmidt, Michael D., and Hod Lipson. "Coevolution of fitness
       predictors." IEEE Transactions on Evolutionary Computation 12.6 (2008):
       736-749.
"""

import logging
from copy import copy, deepcopy
import numpy as np
from ..util.argument_validation import argument_validation
from ..evaluation.evaluation import Evaluation
from ..evolutionary_algorithms.generalized_crowding import (
    GeneralizedCrowdingEA,
)
from .island import Island
from .checkpoint import (
    CheckpointError,
    error_if_different,
    get_array,
    get_value,
    int_array,
    pack_hall_of_fame,
    pack_individuals,
    unpack_hall_of_fame,
    unpack_individuals,
    warn_if_different,
)
from ..chromosomes.multiple_values import (
    MultipleValueChromosomeGenerator,
    SinglePointCrossover,
    SinglePointMutation,
)
from .fitness_predictor import (
    FitnessPredictorFitnessFunction,
    FitnessPredictorIndexGenerator,
)

LOGGER = logging.getLogger(__name__)


class FitnessPredictorIsland(Island):
    """An island utilizing co-evolving fitness predictors

    The coevolution of fitness predictors is a evolutionary scheme meant to
    reduce computation cost and reduce overfitting and bloat.  It is similar
    in spirit to the use of mini-batches in stochastic gradient descent.

    Parameters
    ----------
    evolution_algorithm : EvolutionaryAlgorithm
        The desired algorithm to use in assessing the population
    generator : Generator
        The generator class that returns an instance of a chromosome
    population_size : int
        The desired size of the population
    predictor_population_size  : int (Optional)
        The number of co-evolving fitness predictors. Default is 16.
    predictor_update_frequency  : int (Optional)
        The number of generations between updates to the main fitness function.
        Default is 50.
    predictor_size_ratio : float (0 - 1] (Optional)
        The fraction of the training data  that will be used by fitness
        predictors.  Default is 0.1.
    predictor_computation_ratio : float [0 - 1) (Optional)
        The fraction of total computation that is devoted to evolution of
        fitness predictors. Default is 0.1.
    trainer_population_size  : int (Optional)
        The number of individuals used in training of fitness predictors.
        Default is 16.
    trainer_update_frequency  : int (Optional)
        The number of generations between updates to the trainer population.
        Default is 50.
    hall_of_fame : HallOfFame (Optional)
        The hall of fame object to be used for storing best individuals

    Attributes
    ----------
    generational_age : int
        The number of generational steps that have been executed
    population : list of chromosomes
        The population that is evolving
    hall_of_fame: HallOfFame
        An object containing the best individuals seen in the optimization
    """

    @argument_validation(
        population_size={">=": 0},
        predictor_population_size={">=": 0},
        predictor_update_frequency={">": 0},
        predictor_size_ratio={">": 0, "<=": 1},
        predictor_computation_ratio={">=": 0, "<": 1},
        trainer_population_size={">=": 0},
        trainer_update_frequency={">": 0},
    )
    def __init__(
        self,
        evolution_algorithm,
        generator,
        population_size,
        predictor_population_size=16,
        predictor_update_frequency=50,
        predictor_size_ratio=0.1,
        predictor_computation_ratio=0.1,
        trainer_population_size=16,
        trainer_update_frequency=50,
        hall_of_fame=None,
        test_function=None,
    ):
        super().__init__(
            evolution_algorithm, generator, population_size, None, test_function
        )

        self._hof_w_true_fitness = hall_of_fame
        self._hof_w_predicted_fitness = deepcopy(hall_of_fame)
        self._potential_hof_members = {}

        self._fitness_function = self._ea.evaluation.fitness_function
        self._full_training_data = copy(self._fitness_function.training_data)
        self._full_data_size = len(self._full_training_data)

        self._predictor_population_size = predictor_population_size
        self._predictor_size = max(
            (
                int(predictor_size_ratio * self._full_data_size),
                min((10, self._full_data_size)),
            )
        )
        self._predictor_update_frequency = predictor_update_frequency
        # pylint: disable=C0103
        self._target_predictor_computation_ratio = predictor_computation_ratio

        self._trainer_population_size = trainer_population_size
        self._trainer_update_frequency = trainer_update_frequency

        self._predictor_fitness_function = (
            self._make_fitness_predictor_fitness_function()
        )

        self._predictor_island = self._make_predictor_island()
        self._active_predictor_values = None
        self._update_to_use_best_fitness_predictor()

    @property
    def hall_of_fame(self):
        """The hall of fame object which is updated during evolution"""
        return self._hof_w_true_fitness

    @hall_of_fame.setter
    def hall_of_fame(self, hall_of_fame):
        self._hof_w_true_fitness = hall_of_fame
        self._hof_w_predicted_fitness = deepcopy(hall_of_fame)

    def _execute_generational_step(self):
        LOGGER.debug("I> %d", self.generational_age + 1)
        super()._execute_generational_step()

        self._step_predictor_island_to_maintain_ratio()
        self._update_predictor_if_needed()
        self._update_trainer_if_needed()

    def _make_fitness_predictor_fitness_function(self):
        pred_fit_func = FitnessPredictorFitnessFunction(
            self._full_training_data,
            self._fitness_function,
            self.population,
            self._trainer_population_size,
        )
        return pred_fit_func

    def _make_predictor_island(self):
        index_generator = FitnessPredictorIndexGenerator(self._full_data_size)
        predictor_ea = self._make_predictor_ea(index_generator)
        generator = MultipleValueChromosomeGenerator(
            index_generator, self._predictor_size
        )
        predictor_island = Island(
            predictor_ea, generator, self._predictor_population_size
        )
        predictor_island.evolve(1, suppress_logging=True)
        return predictor_island

    def _make_predictor_ea(self, index_generator):
        crossover = SinglePointCrossover()
        mutation = SinglePointMutation(index_generator)
        evaluation = Evaluation(self._predictor_fitness_function)
        dc_ea = GeneralizedCrowdingEA(
            evaluation,
            crossover,
            mutation,
            crossover_probability=0.5,
            mutation_probability=0.2,
        )
        return dc_ea

    def _step_predictor_island_to_maintain_ratio(self):
        while (
            self._get_predictor_computation_ratio()
            < self._target_predictor_computation_ratio
        ):
            LOGGER.debug("P> %d", self._predictor_island.generational_age + 1)
            self._predictor_island.evolve(1, suppress_logging=True)

    def _update_predictor_if_needed(self):
        if self.generational_age % self._predictor_update_frequency == 0:
            LOGGER.debug("Updating fitness predictor")
            self._update_to_use_best_fitness_predictor()
            self.reset_fitness(self.population)
            if self._hof_w_predicted_fitness is not None:
                self._hof_w_predicted_fitness.clear()
            self.evaluate_population()

    def _update_trainer_if_needed(self):
        if self.generational_age % self._trainer_update_frequency == 0:
            LOGGER.debug("Updating trainer")
            self._add_new_trainer()
            self.reset_fitness(self._predictor_island.population)
            self._predictor_island.evaluate_population()

    def _update_to_use_best_fitness_predictor(self):
        best_predictor = self._predictor_island.get_best_individual()
        self._active_predictor_values = list(best_predictor.values)
        best_subset_data = self._full_training_data[best_predictor.values]
        self._fitness_function.training_data = best_subset_data

    def _add_new_trainer(self):
        best_candidate = self._find_best_new_trainer()
        self._predictor_fitness_function.add_trainer(best_candidate.copy())

    def _find_best_new_trainer(self):
        best_candidate = self.population[0]
        max_variance = 0
        for individual in self.population:
            variance = self._calculate_predictor_variance_of(individual)
            if variance > max_variance:
                max_variance = variance
                best_candidate = individual
        return best_candidate

    def _calculate_predictor_variance_of(self, individual):
        predicted_fitness_list = [
            self._predictor_fitness_function.predict_fitness_for_trainer(
                predictor, individual
            )
            for predictor in self._predictor_island.population
        ]
        try:
            variance = np.var(predicted_fitness_list)
        except (
            ArithmeticError,
            OverflowError,
            FloatingPointError,
            ValueError,
        ):
            variance = np.nan
        return variance

    def _get_predictor_computation_ratio(self):
        predictor_expense = self._predictor_fitness_function.point_eval_count
        island_expense = self._fitness_function.eval_count * self._predictor_size
        return predictor_expense / (predictor_expense + island_expense)

    def _get_potential_hof_members(self):
        self._hof_w_predicted_fitness.update(self.population)
        potential_members = []
        for indv_w_ped_fitness in self._hof_w_predicted_fitness:
            indv_w_true_fitness = deepcopy(indv_w_ped_fitness)
            indv_w_true_fitness.fitness = (
                self._predictor_fitness_function.get_true_fitness_for_trainer(
                    indv_w_true_fitness
                )
            )
            potential_members.append(indv_w_true_fitness)
        return potential_members

    def get_best_individual(self):
        """Finds the individual with the lowest fitness in a population.

        This assures  that the fitness is the true fitness value and not the
        predicted fitness.

        Returns
        -------
        best : chromosomes
            The chromosomes with the lowest fitness value
        """
        best_indv = super().get_best_individual().copy()
        best_indv.fitness = (
            self._predictor_fitness_function.get_true_fitness_for_trainer(best_indv)
        )
        return best_indv

    def _pack_state(self, prefix):
        # pylint: disable=protected-access
        state, arrays = super()._pack_state(prefix)
        pred_fit = self._predictor_fitness_function
        predictor_state, predictor_arrays = self._predictor_island._pack_state(
            f"{prefix}.predictor_island"
        )
        trainer_state, trainer_arrays = pack_individuals(
            pred_fit._trainers, f"{prefix}.trainers"
        )
        hof_state, hof_arrays = pack_hall_of_fame(
            self._hof_w_predicted_fitness, f"{prefix}.predicted_hall_of_fame"
        )
        state.update(
            {
                "full_data_size": int(self._full_data_size),
                "predictor_size": int(self._predictor_size),
                "predictor_island": predictor_state,
                "trainers": trainer_state,
                "next_trainer_to_update": int(pred_fit._next_trainer_to_update),
                "point_eval_count": int(pred_fit.point_eval_count),
                "predicted_hall_of_fame": hof_state,
            }
        )
        arrays.update(predictor_arrays)
        arrays.update(trainer_arrays)
        arrays.update(hof_arrays)
        arrays[f"{prefix}.trainer_true_fitness"] = np.array(
            pred_fit._true_fitness_for_trainers, dtype=np.float64
        )
        arrays[f"{prefix}.active_predictor_values"] = np.array(
            self._active_predictor_values, dtype=np.int64
        )
        return state, arrays

    def _unpack_state(self, state, arrays, prefix):
        # pylint: disable=protected-access,too-many-locals
        error_if_different(
            "training data size",
            get_value(state, "full_data_size", int),
            self._full_data_size,
        )
        error_if_different(
            "fitness predictor size",
            get_value(state, "predictor_size", int, minimum=0),
            self._predictor_size,
        )
        predictor_state = get_value(state, "predictor_island", dict)
        self._check_predictor_genomes(
            predictor_state, arrays, f"{prefix}.predictor_island.population"
        )
        trainer_state = get_value(state, "trainers", dict)
        warn_if_different(
            "trainer population size",
            get_value(trainer_state, "count", int, minimum=0),
            self._trainer_population_size,
        )
        template = self._template_individual()
        trainers = unpack_individuals(
            trainer_state, arrays, f"{prefix}.trainers", template, self._input_dimension()
        )
        if not trainers:
            raise CheckpointError("Checkpoint has no fitness predictor trainers")
        true_fitness = get_array(
            arrays, f"{prefix}.trainer_true_fitness", "f", (len(trainers),)
        )
        next_trainer = get_value(state, "next_trainer_to_update", int, minimum=0)
        if next_trainer >= len(trainers):
            raise CheckpointError("Checkpoint trainer index is out of range")
        active_key = f"{prefix}.active_predictor_values"
        active_values = int_array(
            get_array(arrays, active_key, "iu", (self._predictor_size,)),
            active_key,
            minimum=0,
            maximum=self._full_data_size - 1,
        ).tolist()
        training_subset = self._full_training_data[active_values]
        point_eval_count = get_value(state, "point_eval_count", int, minimum=0)

        restore_predictor_island = self._predictor_island._unpack_state(
            predictor_state, arrays, f"{prefix}.predictor_island"
        )
        restore_island = super()._unpack_state(state, arrays, prefix)
        restore_predicted_hof = unpack_hall_of_fame(
            self._hof_w_predicted_fitness,
            get_value(state, "predicted_hall_of_fame", dict, allow_none=True),
            arrays,
            f"{prefix}.predicted_hall_of_fame",
            template,
            self._input_dimension(),
        )

        def restore():
            restore_predictor_island()
            restore_island()
            restore_predicted_hof()
            pred_fit = self._predictor_fitness_function
            pred_fit._trainers = trainers
            pred_fit._true_fitness_for_trainers = [float(f) for f in true_fitness]
            pred_fit._next_trainer_to_update = next_trainer
            pred_fit.point_eval_count = point_eval_count
            self._active_predictor_values = active_values
            self._fitness_function.training_data = training_subset

        return restore

    def _check_predictor_genomes(self, predictor_state, arrays, prefix):
        """There must be predictors, and every predictor genome must hold
        `predictor_size` integer indices into the training data"""
        count = get_value(
            get_value(predictor_state, "population", dict), "count", int, minimum=0
        )
        if count == 0:
            raise CheckpointError("Checkpoint has no fitness predictors")
        values = get_array(
            arrays, f"{prefix}.values", "iu", (count * self._predictor_size,)
        )
        offsets = get_array(arrays, f"{prefix}.value_offsets", "iu", (count + 1,))
        if np.any(offsets != np.arange(count + 1) * self._predictor_size):
            raise CheckpointError("Checkpoint fitness predictors have the wrong length")
        int_array(values, f"{prefix}.values", minimum=0,
                  maximum=self._full_data_size - 1)
