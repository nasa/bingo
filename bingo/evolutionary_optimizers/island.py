"""
This module contains the code for an island in an island-based GA optimization

it is general enough to work on any representation/fitness
"""
import logging

import numpy as np

from .evolutionary_optimizer import EvolutionaryOptimizer
from .checkpoint import (
    get_value,
    pack_diagnostics,
    pack_individuals,
    type_name,
    unpack_diagnostics,
    unpack_individuals,
    warn_if_different,
)
from ..util.argument_validation import argument_validation

LOGGER = logging.getLogger(__name__)


class Island(EvolutionaryOptimizer):
    """
    Island: a basic unit of evolutionary optimization.  It performs the
    generation and evolution of a single population using a generator and
    evolutionary algorithm, respectively.

    Parameters
    ----------
    evolution_algorithm : `EvolutionaryAlgorithm`
        The desired algorithm to use in assessing the population
    generator : `Generator`
        The generator class that returns an instance of a chromosome
    population_size : int
        The desired size of the population
    hall_of_fame : `HallOfFame`
        (optional) The hall of fame object to be used for storing best
        individuals

    Attributes
    ----------
    generational_age : int
        The number of generational steps that have been executed
    population : list of chromosomes
        The population that is evolving
    hall_of_fame: `HallOfFame`
        An object containing the best individuals seen in the optimization
    test_function: `FitnessFunction`
        (optional) A function which can judges the fitness of an individual,
        independent of the `FitnessFunction` used in evolution

    """

    @argument_validation(population_size={">=": 0})
    def __init__(
        self,
        evolution_algorithm,
        generator,
        population_size,
        hall_of_fame=None,
        test_function=None,
    ):
        super().__init__(hall_of_fame, test_function)
        self._generator = generator
        self.population = [generator() for _ in range(population_size)]
        self._ea = evolution_algorithm
        self._population_size = population_size

    def _do_evolution(self, num_generations):
        for _ in range(num_generations):
            self._execute_generational_step()

    def _execute_generational_step(self):
        self.generational_age += 1
        self.population = self._ea.generational_step(self.population)
        for indv in self.population:
            indv.genetic_age += 1

    def evaluate_population(self):
        """Manually trigger evaluation of population"""
        self._ea.evaluation(self.population)

    def get_best_individual(self):
        """Finds the individual with the lowest fitness in a population

        Returns
        -------
        best : chromosomes
            The chromosomes with the lowest fitness value
        """
        if self.generational_age == 0:
            self.evaluate_population()
        best = self.population[0]
        for indv in self.population:
            if indv.fitness < best.fitness or np.isnan(best.fitness).any():
                best = indv
        return best

    def get_best_fitness(self):
        """ finds the fitness value of the most fit individual

        Returns
        -------
        fitness : numeric
            Fitness of best individual
        """
        return self.get_best_individual().fitness

    def get_fitness_evaluation_count(self):
        """ Gets the number of fitness evaluations performed

        Returns
        -------
        int :
            number of fitness evaluations
        """
        return self._ea.evaluation.eval_count

    def get_ea_diagnostic_info(self):
        """ Gets diagnostic info from the evolutionary algorithm(s)

        Returns
        -------
        EaDiagnosticsSummary :
            summary of evolutionary algorithm diagnostics
        """
        return self._ea.diagnostics

    def _get_potential_hof_members(self):
        return self.population

    def dump_fraction_of_population(self, fraction):
        """Dumps a portion of the population to a list

        Parameters
        ----------
        fraction : float [0.0 - 1.0]
            The fraction of the population to dump

        Returns
        -------
        list of chromosomes :
            A portion of the population
        """
        np.random.shuffle(self.population)
        index = int(round(fraction * len(self.population)))
        dumped_population = self.population[:index]
        self.population = self.population[index:]
        return dumped_population

    def regenerate_population(self):
        """Randomly regenerates the population"""
        self.population = [
            self._generator() for _ in range(len(self.population))
        ]

    def reset_fitness(self, population=None):
        """
        Mark each individual in the population as needing fitness evaluation

        Parameters
        ----------
        population: list of `Chromosome`
            (Optional) Population to be reset. Default: the island's current
            population
        """
        if population is None:
            population = self.population

        for indv in population:
            indv.fit_set = False

    def _template_individual(self):
        if self.population:
            return self.population[0]
        return self._generator()

    def _pack_state(self, prefix):
        state, arrays = super()._pack_state(prefix)
        pop_state, pop_arrays = pack_individuals(self.population, f"{prefix}.population")
        diag_state, diag_arrays = pack_diagnostics(
            self._ea.diagnostics, f"{prefix}.diagnostics"
        )
        state.update(
            {
                "population": pop_state,
                "diagnostics": diag_state,
                "fitness_evaluation_count": int(self._ea.evaluation.eval_count),
                "evolutionary_algorithm": type_name(self._ea),
                "fitness_function": type_name(self._ea.evaluation.fitness_function),
            }
        )
        arrays.update(pop_arrays)
        arrays.update(diag_arrays)
        return state, arrays

    def _unpack_state(self, state, arrays, prefix):
        warn_if_different(
            "evolutionary algorithm",
            get_value(state, "evolutionary_algorithm", str),
            type_name(self._ea),
        )
        warn_if_different(
            "fitness function",
            get_value(state, "fitness_function", str),
            type_name(self._ea.evaluation.fitness_function),
        )
        pop_state = get_value(state, "population", dict)
        warn_if_different(
            "population size",
            get_value(pop_state, "count", int, minimum=0),
            len(self.population),
        )
        template = self._template_individual()
        population = unpack_individuals(
            pop_state, arrays, f"{prefix}.population", template, self._input_dimension()
        )
        restore_diagnostics = unpack_diagnostics(
            self._ea.diagnostics,
            get_value(state, "diagnostics", dict),
            arrays,
            f"{prefix}.diagnostics",
        )
        eval_count = get_value(state, "fitness_evaluation_count", int, minimum=0)
        restore_base = super()._unpack_state(state, arrays, prefix)

        def restore():
            restore_base()
            restore_diagnostics()
            self.population = population
            self._ea.evaluation.eval_count = eval_count

        return restore

    def _input_dimension(self):
        # pylint: disable=import-outside-toplevel,protected-access
        from ..symbolic_regression._expression_regression_objective import (
            _ExpressionRegressionObjective,
        )

        # Only the rebuilt optimizer's own configuration is trusted here: the
        # generator's input dimension and the regression objective's X.  When
        # both are known, the smaller one bounds safe variable indices.
        dimensions = []
        component_generator = getattr(self._generator, "component_generator", None)
        generator_dimension = getattr(component_generator, "input_x_dimension", None)
        if generator_dimension is not None:
            dimensions.append(int(generator_dimension))
        fitness_function = self._ea.evaluation.fitness_function
        if isinstance(fitness_function, _ExpressionRegressionObjective):
            x = getattr(fitness_function._objective_data, "X", None)
            if isinstance(x, np.ndarray) and x.ndim == 2:
                dimensions.append(x.shape[1])
        return min(dimensions) if dimensions else None
