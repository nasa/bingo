# pylint: disable=c-extension-no-member,no-name-in-module
"""The parallel implementation of the Archipelago

This module defines the Archipelago data structure that runs in parallel on
multiple processors.
"""

from copy import deepcopy
import os
import warnings
from datetime import datetime
import logging

import numpy as np

try:
    import dill
    from mpi4py import MPI
except ModuleNotFoundError as error:
    if error.name not in ("dill", "mpi4py"):
        raise
    raise ImportError(
        "ParallelArchipelago requires the MPI extra. "
        'Install it with `pip install "bingo-nasa[MPI]"`.'
    ) from error

from .archipelago import Archipelago
from .checkpoint import (
    CheckpointError,
    CheckpointWarning,
    get_value,
    read_checkpoint,
    warn_if_different,
    write_checkpoint,
)
from .evolutionary_optimizer import CHECKPOINT_PREFIX
from ..util.log import INFO, DETAILED_INFO

LOGGER = logging.getLogger(__name__)

MPI.pickle.__init__(dill.dumps, dill.loads)  # pylint: disable=unnecessary-dunder-call

AGE_UPDATE = 2
EXIT_NOTIFICATION = 3
MIGRATION = 4


class ParallelArchipelago(Archipelago):
    """A collection of islands that evolves in parallel

    Evolution of the Archipelago involves independent evolution of Islands
    combined with periodic migration of individuals between random pairs of
    islands. Each mpi process is responsible for the evolution of a single
    island which has two effects:
     1) scaling to more islands requires use of more processes
     2) scripts written for the Parallel Archipelago should be independent of
        the number of processors: i.e., scripts don't need to be changed in
        order to run with more processors. Simply run the same script with more
        mpi processes.

    Parameters
    ----------
    island : `Island`
        The island that the processor will evolve
    non_blocking : bool
        Specifies whether to use blocking or non-blocking execution. Default
        is non-blocking (True).
    sync_frequency : int, optional
        How frequently to update the average age for each island. Default 10.

    Attributes
    ----------
    island : `Island`
        The island where the current processor's evolution occurs
    generational_age: int
        The number of generations the archipelago has been evolved
    hall_of_fame: HallOfFame
        An object containing the best individuals seen in the archipelago
    """

    def __init__(
        self,
        island,
        hall_of_fame=None,
        non_blocking=True,
        sync_frequency=10,
        test_function=None,
    ):
        self.comm = MPI.COMM_WORLD
        self.comm_rank = self.comm.Get_rank()
        self.comm_size = self.comm.Get_size()
        super().__init__(self.comm_size, hall_of_fame, test_function)
        self.island = island
        self._non_blocking = non_blocking
        self._sync_frequency = sync_frequency
        if self.island.hall_of_fame is None:
            self.island.hall_of_fame = deepcopy(self.hall_of_fame)

    def get_best_fitness(self):
        """Gets the fitness of most fit member

        Returns
        -------
        fitness : numeric
            Fitness of best individual in the archipelago
        """
        best_on_proc = self.island.get_best_fitness()
        best_fitness = self.comm.allreduce(best_on_proc, op=MPI.MIN)
        return best_fitness

    def get_best_individual(self):
        """Returns the best individual

        Returns
        -------
        chromosomes :
            The individual with lowest fitness
        """
        best_on_proc = self.island.get_best_individual()
        all_best_indvs = self.comm.allgather(best_on_proc)
        best_indv = min(all_best_indvs, key=lambda x: x.fitness)
        return best_indv

    def _step_through_generations(self, num_steps):
        if self._non_blocking:
            if num_steps < self._sync_frequency:
                self._sync_frequency = 1
            self._non_blocking_execution(num_steps)
        else:
            self.island.evolve(
                num_steps, hall_of_fame_update=False, suppress_logging=True
            )

    def _non_blocking_execution(self, num_steps):
        if self.comm_rank == 0:
            self._non_blocking_execution_main(num_steps)
        else:
            self._non_blocking_execution_helper()

    def _non_blocking_execution_main(self, num_steps):
        total_age = {}
        average_age = self.generational_age
        target_age = average_age + num_steps

        while average_age < target_age:
            self.island.evolve(
                self._sync_frequency,
                hall_of_fame_update=False,
                suppress_logging=True,
            )
            self._gather_updated_ages(total_age)
            average_age = (sum(total_age.values())) / self.comm.size

        self._send_exit_notifications()
        self.comm.Barrier()
        self._gather_updated_ages(total_age)

    def _gather_updated_ages(self, total_age):
        total_age.update({0: self.island.generational_age})
        status = MPI.Status()
        while self.comm.iprobe(source=MPI.ANY_SOURCE, tag=AGE_UPDATE, status=status):
            data = self.comm.recv(source=status.Get_source(), tag=AGE_UPDATE)
            total_age.update(data)

    def _send_exit_notifications(self):
        for destination in range(1, self.comm_size):
            req = self.comm.isend(True, dest=destination, tag=EXIT_NOTIFICATION)
            req.Wait()

    def _non_blocking_execution_helper(self):
        self._send_updated_age()
        while not self._has_exit_notification():
            self.island.evolve(
                self._sync_frequency,
                hall_of_fame_update=False,
                suppress_logging=True,
            )
            self._send_updated_age()
        self.comm.Barrier()

    def _has_exit_notification(self):
        if self.comm.iprobe(source=0, tag=EXIT_NOTIFICATION):
            _ = self.comm.recv(source=0, tag=EXIT_NOTIFICATION)
            return True
        return False

    def _send_updated_age(self):
        data = {self.comm_rank: self.island.generational_age}
        req = self.comm.isend(data, dest=0, tag=AGE_UPDATE)
        req.Wait()

    def _coordinate_migration_between_islands(self):
        if self.comm_rank == 0:
            LOGGER.log(DETAILED_INFO, "Performing migration between Islands")
        partner = self._get_migration_partner()
        if partner is not None:
            self._population_exchange_program(partner)
            self.island.reset_fitness()

    def _get_migration_partner(self):
        if self.comm_rank == 0:
            island_partners = self._shuffle_island_indices()
        else:
            island_partners = None
        island_partners = self.comm.bcast(island_partners, root=0)
        island_index = island_partners.index(self.comm_rank)
        if island_index % 2 == 0:
            partner_index = island_index + 1
            if partner_index < self.comm_size:
                partner = island_partners[partner_index]
            else:
                partner = None
            LOGGER.debug("    %d <-> %s", self.comm_rank, str(partner))
        else:
            partner_index = island_index - 1
            partner = island_partners[partner_index]
        return partner

    def _shuffle_island_indices(self):
        indices = list(range(self._num_islands))
        np.random.shuffle(indices)
        return indices

    def _population_exchange_program(self, partner):
        population_to_send = self.island.dump_fraction_of_population(0.5)
        received_population = self.comm.sendrecv(
            population_to_send,
            dest=partner,
            sendtag=MIGRATION,
            source=partner,
            recvtag=MIGRATION,
        )
        self.island.population += received_population

    def _log_evolution(self, start_time):
        elapsed_time = datetime.now() - start_time
        LOGGER.log(
            DETAILED_INFO,
            "Evolution time %s\t age %d\t fitness %.3le",
            elapsed_time,
            self.island.generational_age,
            self.get_best_fitness(),
        )

    def _get_potential_hof_members(self):
        self.island.update_hall_of_fame()
        potential_members = list(self.island.hall_of_fame)
        all_potential_members = self.comm.allgather(potential_members)
        all_potential_members = [i for hof in all_potential_members for i in hof]
        return all_potential_members

    def get_fitness_evaluation_count(self):
        """Gets the total number of fitness evaluations performed

        Returns
        -------
        int :
            number of fitness evaluations
        """
        my_eval_count = self.island.get_fitness_evaluation_count()
        total_eval_count = self.comm.allreduce(my_eval_count, op=MPI.SUM)
        return total_eval_count

    def get_ea_diagnostic_info(self):
        """Gets diagnostic info from the evolutionary algorithm(s)

        Returns
        -------
        EaDiagnosticsSummary :
            summary of evolutionary algorithm diagnostics
        """
        my_diagnostics = self.island.get_ea_diagnostic_info()
        all_diagnostics = self.comm.allgather(my_diagnostics)
        return sum(all_diagnostics)

    def dump_to_file(self, filename):
        """Save the evolutionary state to a data-only checkpoint file

        The islands of all processes are gathered and written by the root
        process.  See `EvolutionaryOptimizer.dump_to_file`.

        Parameters
        ----------
        filename : str
            the name of the checkpoint file (written exactly as given)
        """
        if self.comm_rank == 0:
            LOGGER.log(INFO, "Saving checkpoint: %s", filename)

        island_state, error = None, None
        try:
            # pylint: disable=protected-access
            island_state = self.island._pack_state(
                f"{CHECKPOINT_PREFIX}.island{self.comm_rank}"
            )
        except Exception as err:  # pylint: disable=broad-exception-caught
            error = err  # re-raised on all processes to avoid a deadlock
        self._raise_if_any_rank_failed(error, "Saving")
        all_island_states = self.comm.gather(island_state, root=0)

        if self.comm_rank == 0:
            try:
                state, arrays = self._pack_state(CHECKPOINT_PREFIX)
                state["islands"] = []
                for island_meta, island_arrays in all_island_states:
                    state["islands"].append(island_meta)
                    arrays.update(island_arrays)
                write_checkpoint(filename, {"state": state}, arrays)
            except Exception as err:  # pylint: disable=broad-exception-caught
                error = err
        self._raise_if_any_rank_failed(error, "Saving")
        if self.comm_rank == 0:
            LOGGER.log(DETAILED_INFO, "Saved successfully")

    def load_from_file(self, filename):
        """Restore evolutionary state from a checkpoint file

        Must be called by all processes.  The root process reads the file and
        distributes the islands.  No process is modified unless the
        checkpoint is valid on all processes.  If the number of processes differs from the
        number of islands in the checkpoint, islands are reused cyclically
        (more processes) or truncated (fewer processes), and a
        `CheckpointWarning` is issued.  See `EvolutionaryOptimizer.load_from_file`.

        Parameters
        ----------
        filename : str
            the name of a checkpoint file written by `dump_to_file`
        """
        payloads, shared, error = None, None, None
        if self.comm_rank == 0:
            LOGGER.log(INFO, "Loading checkpoint file: %s", filename)
            try:
                payloads, shared = self._read_and_split_checkpoint(filename)
            except Exception as err:  # pylint: disable=broad-exception-caught
                error = err  # re-raised on all processes to avoid a deadlock
        self._raise_if_any_rank_failed(error, "Loading")

        payload = self.comm.scatter(payloads, root=0)
        shared = self.comm.bcast(shared, root=0)
        error, restores = None, []
        try:
            with warnings.catch_warnings():
                if self.comm_rank != 0:
                    warnings.simplefilter("ignore", CheckpointWarning)
                restores.append(
                    self._unpack_state(shared[0], shared[1], CHECKPOINT_PREFIX)
                )
                # pylint: disable=protected-access
                restores.append(self.island._unpack_state(*payload))
        except Exception as err:  # pylint: disable=broad-exception-caught
            error = err  # re-raised on all processes to avoid a deadlock
        self._raise_if_any_rank_failed(error, "Loading")
        for restore in restores:
            restore()

        if self.comm_rank == 0:
            LOGGER.log(DETAILED_INFO, "Loaded successfully")

    def _read_and_split_checkpoint(self, filename):
        metadata, arrays = read_checkpoint(filename)
        state = get_value(metadata, "state", dict)
        island_states = get_value(state, "islands", list)
        if not island_states:
            raise CheckpointError("Checkpoint contains no islands")
        warn_if_different(
            "number of islands (MPI processes)", len(island_states), self.comm_size
        )
        payloads = []
        for rank in range(self.comm_size):
            source = rank % len(island_states)
            prefix = f"{CHECKPOINT_PREFIX}.island{source}"
            island_arrays = {
                k: v for k, v in arrays.items() if k.startswith(f"{prefix}.")
            }
            payloads.append((island_states[source], island_arrays, prefix))
        hof_prefix = f"{CHECKPOINT_PREFIX}.hall_of_fame."
        shared_arrays = {k: v for k, v in arrays.items() if k.startswith(hof_prefix)}
        return payloads, (state, shared_arrays)

    def _raise_if_any_rank_failed(self, error, action):
        messages = self.comm.allgather(None if error is None else str(error))
        if error is not None:
            raise error
        for rank, message in enumerate(messages):
            if message is not None:
                raise CheckpointError(
                    f"{action} checkpoint failed on process {rank}: {message}"
                )

    def _pack_state(self, prefix):
        state, arrays = super()._pack_state(prefix)
        state["sync_frequency"] = int(self._sync_frequency)
        return state, arrays

    def _unpack_state(self, state, arrays, prefix):
        sync_frequency = get_value(state, "sync_frequency", int, minimum=1)
        restore_base = super()._unpack_state(state, arrays, prefix)

        def restore():
            restore_base()
            self._sync_frequency = sync_frequency

        return restore

    def _input_dimension(self):
        # pylint: disable=protected-access
        return self.island._input_dimension()

    def _template_individual(self):
        # pylint: disable=protected-access
        return self.island._template_individual()

    def _remove_stale_checkpoint(self):
        if self.comm_rank == 0:
            LOGGER.debug(
                "Removing stale checkpoint file: %s",
                self._previous_checkpoints[0],
            )
            os.remove(self._previous_checkpoints.pop(0))
