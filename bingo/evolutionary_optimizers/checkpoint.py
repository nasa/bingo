"""Data-only checkpoint files for evolutionary optimizers.

Checkpoints are NumPy ``.npz`` archives holding the evolutionary state of an
optimizer: populations, halls of fame, fitness values, ages, convergence
bookkeeping, evaluation counts and EA diagnostics.  A JSON document stored in
the archive describes the format version, scalar state and a short summary of
the optimizer configuration.

Checkpoints are written without code, callables or training data.  They are
loaded with ``allow_pickle=False`` (no unpickling) into an optimizer that the
user has rebuilt with the same configuration (fitness function, generators,
evolutionary algorithm, etc.).  Individuals are stored as packed numerical
arrays with offsets, so an AGraph checkpoint can be restored with either the
Python or the C++ AGraph backend regardless of which backend wrote it.
"""

import json
import numbers
import warnings

import numpy as np

FORMAT_NAME = "bingo-checkpoint"
FORMAT_VERSION = 1

_METADATA_KEY = "metadata"
_ZIP_SIGNATURES = (b"PK\x03\x04", b"PK\x05\x06")
_SIMPLIFICATIONS = ("cas", "reduce")
_AGRAPH_KIND = "EvolvableExpression"
_INT64 = np.iinfo(np.int64)
_INT32 = np.iinfo(np.int32)


class CheckpointError(ValueError):
    """Raised when a checkpoint is invalid or cannot be restored."""


class CheckpointWarning(UserWarning):
    """Warns about compatible differences between a checkpoint and the
    optimizer it is restored into."""


# --------------------------------------------------------------------------- #
#  File IO                                                                     #
# --------------------------------------------------------------------------- #


def write_checkpoint(filename, metadata, arrays):
    """Write a checkpoint file

    Parameters
    ----------
    filename : str
        Path of the checkpoint file.  It is written exactly as given (no
        extension is appended).
    metadata : dict
        JSON-serializable scalar state and configuration description
    arrays : dict of str: numpy.ndarray
        Numerical state arrays
    """
    document = {"format": FORMAT_NAME, "version": FORMAT_VERSION}
    document.update(metadata)
    contents = {_METADATA_KEY: np.array(json.dumps(document))}
    for key, value in arrays.items():
        if key == _METADATA_KEY:
            raise ValueError(f"'{_METADATA_KEY}' is a reserved checkpoint key")
        value = np.asarray(value)
        if value.dtype.hasobject:
            raise TypeError(f"Checkpoint array '{key}' has an object dtype")
        contents[key] = value
    with open(filename, "wb") as checkpoint_file:
        np.savez_compressed(checkpoint_file, **contents)


def read_checkpoint(filename):
    """Read and validate the container of a checkpoint file

    Parameters
    ----------
    filename : str
        Path of the checkpoint file

    Returns
    -------
    metadata : dict
        The decoded JSON metadata
    arrays : dict of str: numpy.ndarray
        All numerical arrays in the checkpoint

    Raises
    ------
    CheckpointError
        If the file is not a valid checkpoint of a supported version.
    """
    with open(filename, "rb") as checkpoint_file:
        signature = checkpoint_file.read(4)
    if signature not in _ZIP_SIGNATURES:
        raise CheckpointError(
            f"'{filename}' is not a bingo .npz checkpoint. Pickle-based "
            "checkpoints from earlier versions of bingo are not supported."
        )
    try:
        with np.load(filename, allow_pickle=False) as npz_file:
            arrays = {key: npz_file[key] for key in npz_file.files}
    except Exception as err:  # pylint: disable=broad-exception-caught
        # corrupted archives raise many types (zipfile, zlib, ValueError, ...)
        raise CheckpointError(f"Could not read checkpoint '{filename}': {err}") from err

    for key, value in arrays.items():
        if value.dtype.hasobject:  # rejected by allow_pickle=False; kept explicit
            raise CheckpointError(f"Checkpoint array '{key}' has an object dtype")

    raw_metadata = arrays.pop(_METADATA_KEY, None)
    if raw_metadata is None or raw_metadata.shape != () or raw_metadata.dtype.kind != "U":
        raise CheckpointError(f"'{filename}' has no valid checkpoint metadata")
    try:
        metadata = json.loads(str(raw_metadata[()]))
    except json.JSONDecodeError as err:
        raise CheckpointError(f"Checkpoint metadata is not valid JSON: {err}") from err
    if not isinstance(metadata, dict) or metadata.get("format") != FORMAT_NAME:
        raise CheckpointError(f"'{filename}' is not a bingo checkpoint")
    if metadata.get("version") != FORMAT_VERSION:
        raise CheckpointError(
            f"Unsupported checkpoint format version {metadata.get('version')!r}; "
            f"this version of bingo reads version {FORMAT_VERSION}"
        )
    return metadata, arrays


# --------------------------------------------------------------------------- #
#  Validation helpers                                                          #
# --------------------------------------------------------------------------- #


def get_value(mapping, key, expected_type, allow_none=False, minimum=None):
    """Get a value from checkpoint metadata, checking its type (and minimum)"""
    if not isinstance(mapping, dict) or key not in mapping:
        raise CheckpointError(f"Checkpoint metadata is missing '{key}'")
    value = mapping[key]
    if value is None and allow_none:
        return None
    if expected_type is int:
        valid = isinstance(value, int) and not isinstance(value, bool)
    elif expected_type is float:
        valid = isinstance(value, (int, float)) and not isinstance(value, bool)
    else:
        valid = isinstance(value, expected_type)
    if not valid or (minimum is not None and value < minimum):
        raise CheckpointError(f"Checkpoint metadata '{key}' has an invalid value")
    return float(value) if expected_type is float else value


def int_array(array, key, minimum=None, maximum=None):
    """Convert an integer checkpoint array to int64, rejecting out-of-range values

    Bounds are compared as Python integers, so neither signed nor unsigned
    values can overflow during the check.
    """
    lower = _INT64.min if minimum is None else minimum
    upper = _INT64.max if maximum is None else maximum
    if array.size and (int(array.min()) < lower or int(array.max()) > upper):
        raise CheckpointError(f"Checkpoint array '{key}' has values out of range")
    return array.astype(np.int64)


def get_array(arrays, key, kinds, shape):
    """Get an array from a checkpoint, checking its dtype kind and shape

    Parameters
    ----------
    arrays : dict of str: numpy.ndarray
    key : str
    kinds : str
        allowed numpy dtype kinds, e.g. "iu" for integers
    shape : tuple
        expected shape; ``None`` entries match any length
    """
    if key not in arrays:
        raise CheckpointError(f"Checkpoint is missing array '{key}'")
    value = arrays[key]
    if value.dtype.kind not in kinds:
        raise CheckpointError(f"Checkpoint array '{key}' has invalid dtype {value.dtype}")
    if value.ndim != len(shape) or any(
        exp is not None and act != exp for act, exp in zip(value.shape, shape)
    ):
        raise CheckpointError(
            f"Checkpoint array '{key}' has shape {value.shape}, expected {shape}"
        )
    return value


def warn_if_different(description, saved, current):
    """Warn about a compatible configuration difference"""
    if saved != current:
        warnings.warn(
            f"Checkpoint {description} ({saved!r}) differs from the current "
            f"optimizer ({current!r}); restoring anyway.",
            CheckpointWarning,
            stacklevel=3,
        )


def error_if_different(description, saved, current):
    """Raise an error for an incompatible configuration difference"""
    if saved != current:
        raise CheckpointError(
            f"Checkpoint {description} ({saved!r}) is incompatible with the "
            f"current optimizer ({current!r})"
        )


def type_name(obj):
    """Qualified class name of an object (None for None)"""
    if obj is None:
        return None
    return f"{type(obj).__module__}.{type(obj).__qualname__}"


# --------------------------------------------------------------------------- #
#  Individuals                                                                 #
# --------------------------------------------------------------------------- #


def _chromosome_kind(individual):
    # pylint: disable=import-outside-toplevel
    from ..chromosomes.multiple_values import MultipleValueChromosome
    from ..chromosomes.multiple_floats import MultipleFloatChromosome
    from ..expressions.agraph.evolvable import EvolvableExpression

    cls = type(individual)
    if cls is EvolvableExpression:
        return _AGRAPH_KIND
    if cls in (MultipleValueChromosome, MultipleFloatChromosome):
        return cls.__name__
    raise TypeError(f"Checkpointing does not support chromosome type {type_name(individual)}")


def _offsets(lengths):
    offsets = np.zeros(len(lengths) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    return offsets


def _fitness_value(individual):
    fitness = individual.fitness
    if fitness is None:
        return np.nan, True
    if isinstance(fitness, numbers.Real) and not isinstance(fitness, bool):
        return float(fitness), False
    if isinstance(fitness, np.ndarray) and fitness.shape == () and fitness.dtype.kind == "f":
        return float(fitness), False
    raise TypeError("Checkpointing supports only scalar numeric fitness values")


def pack_individuals(individuals, prefix):
    """Pack a list of chromosomes into numerical arrays

    Parameters
    ----------
    individuals : list of `Chromosome`
    prefix : str
        key prefix for the arrays

    Returns
    -------
    metadata : dict
        JSON-serializable description of the packed individuals
    arrays : dict of str: numpy.ndarray
    """
    individuals = list(individuals)
    metadata = {"count": len(individuals), "kind": None}
    if not individuals:
        return metadata, {}

    kinds = {_chromosome_kind(i) for i in individuals}
    if len(kinds) != 1:
        raise TypeError("Checkpointing requires all individuals in a group to share a type")
    kind = kinds.pop()
    metadata["kind"] = kind

    fitness, fitness_is_none = zip(*(_fitness_value(i) for i in individuals))
    arrays = {
        "genetic_age": np.array([i.genetic_age for i in individuals], dtype=np.int64),
        "fitness": np.array(fitness, dtype=np.float64),
        "fitness_is_none": np.array(fitness_is_none, dtype=bool),
        "fit_set": np.array([i.fit_set for i in individuals], dtype=bool),
    }
    if kind == _AGRAPH_KIND:
        _pack_expressions([i.expression for i in individuals], metadata, arrays)
    else:
        _pack_values(individuals, arrays)
    return metadata, {f"{prefix}.{key}": value for key, value in arrays.items()}


def _pack_values(individuals, arrays):
    values = [np.asarray(i.values) for i in individuals]
    for value in values:
        if value.ndim != 1 or value.dtype.kind not in "biuf":
            raise TypeError("Checkpointing supports only 1-D numeric chromosome values")
    offsets = _offsets([len(v) for v in values])
    packed = np.concatenate(values)
    # Packing upcasts mixed value types; refuse conversions that lose
    # information (e.g., large integers stored with floats).
    flat = packed.tolist()
    for indv, start, end in zip(individuals, offsets[:-1], offsets[1:]):
        restored, original = flat[start:end], list(indv.values)
        if restored != original and not all(  # a != a is True only for NaN
            a == b or (a != a and b != b)  # pylint: disable=comparison-with-itself
            for a, b in zip(restored, original)
        ):
            raise TypeError(
                "Chromosome values cannot be checkpointed without loss; use one "
                "numeric type for the values of a population"
            )
    arrays["value_offsets"] = offsets
    arrays["values"] = packed


def _pack_expressions(expressions, metadata, arrays):
    commands = [np.asarray(e.raw_command_array, dtype=np.uint8) for e in expressions]
    constants = [np.asarray(e.raw_constants, dtype=np.float64) for e in expressions]
    integers = [np.asarray(e.raw_integers, dtype=np.int64) for e in expressions]
    fit_attempted = np.array([e.is_fitted for e in expressions], dtype=bool)

    # Simplified constants (e.g., from fitting or commit_fit) are stored when
    # they differ from the raw constants, whether or not a fit is current:
    # clear_fit() keeps them, and they determine predictions.
    simplified = []
    for expr, raw in zip(expressions, constants):
        values = tuple(expr.constants)
        simplified.append(
            np.asarray(values, dtype=np.float64)
            if values and values != tuple(raw)
            else None
        )

    metadata["variable_schemas"], arrays["variable_index"] = _pack_variable_schemas(
        expressions
    )
    arrays["command_offsets"] = _offsets([len(c) for c in commands])
    arrays["commands"] = np.concatenate(commands).reshape(-1, 3)
    arrays["constant_offsets"] = _offsets([len(c) for c in constants])
    arrays["constants"] = np.concatenate(constants)
    arrays["integer_offsets"] = _offsets([len(i) for i in integers])
    arrays["integers"] = np.concatenate(integers)
    arrays["fit_attempted"] = fit_attempted
    arrays["has_simplified_constants"] = np.array(
        [c is not None for c in simplified], dtype=bool
    )
    simplified = [np.empty(0) if c is None else c for c in simplified]
    arrays["simplified_constant_offsets"] = _offsets([len(c) for c in simplified])
    arrays["simplified_constants"] = np.concatenate(simplified).astype(np.float64)
    arrays["simplification"] = np.array(
        [_SIMPLIFICATIONS.index(e.simplification) for e in expressions], dtype=np.uint8
    )
    arrays["propagate_constants"] = np.array(
        [e.propagate_constants for e in expressions], dtype=bool
    )


def _pack_variable_schemas(expressions):
    schemas = []
    index = np.full(len(expressions), -1, dtype=np.int64)
    for i, expr in enumerate(expressions):
        if expr.variables is not None:
            schema = list(expr.variables)
            if schema not in schemas:
                schemas.append(schema)
            index[i] = schemas.index(schema)
    return schemas, index


def unpack_individuals(metadata, arrays, prefix, template, input_dimension=None):
    """Rebuild chromosomes from packed arrays

    Parameters
    ----------
    metadata : dict
        description written by `pack_individuals`
    arrays : dict of str: numpy.ndarray
        checkpoint arrays
    prefix : str
        key prefix for the arrays
    template : `Chromosome` or None
        An individual produced by the current optimizer.  It determines the
        chromosome class (and AGraph backend) that is restored.
    input_dimension : int or None
        Number of input variables, taken from the current optimizer's own
        configuration (never from the checkpoint).  AGraph individuals
        referencing variables beyond it are rejected, as are any that
        reference input variables when it is None.

    Returns
    -------
    list of `Chromosome`
    """
    count = get_value(metadata, "count", int)
    if count < 0:
        raise CheckpointError("Checkpoint individual count is negative")
    if count == 0:
        return []
    kind = get_value(metadata, "kind", str)
    if template is None:
        raise CheckpointError("Cannot restore individuals without a template individual")
    error_if_different("chromosome type", kind, _chromosome_kind(template))

    def get(name, kinds, shape):
        return get_array(arrays, f"{prefix}.{name}", kinds, shape)

    genetic_age = int_array(
        get("genetic_age", "iu", (count,)), f"{prefix}.genetic_age", minimum=0
    )
    fitness = get("fitness", "f", (count,))
    fitness_is_none = get("fitness_is_none", "b", (count,))
    fit_set = get("fit_set", "b", (count,))

    if kind == _AGRAPH_KIND:
        individuals = _unpack_expressions(metadata, get, count, template, input_dimension)
    else:
        individuals = _unpack_values(get, count, type(template))

    for i, indv in enumerate(individuals):
        indv.genetic_age = int(genetic_age[i])
        if not fitness_is_none[i]:
            indv.fitness = float(fitness[i])
        indv.fit_set = bool(fit_set[i])
    return individuals


def _unpack_values(get, count, chromosome_class):
    values = get("values", "biuf", (None,))
    offsets = _get_offsets_from(get, "value_offsets", count, len(values))
    return [
        chromosome_class(values[offsets[i]:offsets[i + 1]].tolist()) for i in range(count)
    ]


def _get_offsets_from(get, name, count, data_length):
    offsets = int_array(get(name, "iu", (count + 1,)), name, minimum=0)
    if offsets[0] != 0 or offsets[-1] != data_length or np.any(np.diff(offsets) < 0):
        raise CheckpointError(f"Checkpoint offsets '{name}' are inconsistent")
    return offsets


def _unpack_expressions(metadata, get, count, template, input_dimension):
    # pylint: disable=import-outside-toplevel,too-many-locals
    from ..expressions.agraph.evolvable import EvolvableExpression
    from ..expressions.agraph.pyagraph.operators import VARIABLE

    expression_class = type(template.expression)
    commands = get("commands", "u", (None, 3))
    if commands.dtype != np.uint8:
        raise CheckpointError("Checkpoint AGraph commands must be uint8")
    constants = get("constants", "f", (None,))
    integers = int_array(get("integers", "iu", (None,)), "integers",
                         minimum=int(_INT32.min), maximum=int(_INT32.max))
    simplified = get("simplified_constants", "f", (None,))
    command_offsets = _get_offsets_from(get, "command_offsets", count, len(commands))
    constant_offsets = _get_offsets_from(get, "constant_offsets", count, len(constants))
    integer_offsets = _get_offsets_from(get, "integer_offsets", count, len(integers))
    simplified_offsets = _get_offsets_from(
        get, "simplified_constant_offsets", count, len(simplified)
    )
    fit_attempted = get("fit_attempted", "b", (count,))
    has_simplified = get("has_simplified_constants", "b", (count,))
    propagate = get("propagate_constants", "b", (count,))
    simplification = int_array(get("simplification", "u", (count,)), "simplification",
                               maximum=len(_SIMPLIFICATIONS) - 1)

    schemas = get_value(metadata, "variable_schemas", list)
    for schema in schemas:
        if not isinstance(schema, list) or not all(isinstance(s, str) for s in schema):
            raise CheckpointError("Checkpoint AGraph variable schemas are invalid")
    variable_index = int_array(get("variable_index", "i", (count,)), "variable_index",
                               minimum=-1, maximum=len(schemas) - 1)
    if np.any(~has_simplified & (np.diff(simplified_offsets) != 0)):
        raise CheckpointError("Checkpoint AGraph simplified constants are inconsistent")
    # 2. empty stacks (including repeated offsets) cannot be simplified safely
    if np.any(np.diff(command_offsets) == 0):
        raise CheckpointError("Checkpoint AGraph has an empty command stack")

    # Variable indices are bounded by the input dimension of the rebuilt
    # optimizer; a checkpointed variable schema can only tighten the bound.
    if input_dimension is None:
        input_dimension = 0
        if np.any(commands[:, 0] == VARIABLE):
            raise CheckpointError(
                "Cannot restore AGraph individuals that reference input variables: "
                "the input dimension could not be established from the current "
                "optimizer (neither its generator's component_generator."
                "input_x_dimension nor its regression fitness function's X)"
            )
    variable_limit = np.full(count, input_dimension)
    schema_lengths = np.array([len(schema) for schema in schemas] + [input_dimension])
    variable_limit = np.minimum(variable_limit, schema_lengths[variable_index])
    validate_command_arrays(commands, command_offsets, np.diff(constant_offsets),
                            np.diff(integer_offsets), variable_limit)

    individuals = []
    for i in range(count):
        expr = expression_class(
            simplification=_SIMPLIFICATIONS[simplification[i]],
            propagate_constants=bool(propagate[i]),
            variables=schemas[variable_index[i]] if variable_index[i] >= 0 else None,
        )
        expr.raw_command_array = commands[command_offsets[i]:command_offsets[i + 1]].copy()
        expr.raw_constants = constants[constant_offsets[i]:constant_offsets[i + 1]].tolist()
        expr.raw_integers = integers[integer_offsets[i]:integer_offsets[i + 1]].tolist()
        if has_simplified[i]:
            values = simplified[simplified_offsets[i]:simplified_offsets[i + 1]].tolist()
            if len(values) != len(expr.constants):
                raise CheckpointError(
                    "Checkpoint AGraph simplified constants have the wrong length"
                )
            expr.constants = values
        # pylint: disable=protected-access
        expr._set_fit_attempted(bool(fit_attempted[i]))
        individuals.append(EvolvableExpression(expr))
    return individuals


def validate_command_arrays(commands, offsets, num_constants, num_integers, num_variables):
    # pylint: disable=too-many-locals
    """Check that packed AGraph command arrays are well-formed acyclic graphs

    Operator IDs must be known, operator arguments must reference earlier
    rows of the same individual, and constant/integer/variable terminals must
    reference existing values.  This is checked before any native expression
    object is built.

    Parameters
    ----------
    commands : numpy.ndarray of uint8, shape (N, 3)
        command arrays of all individuals, concatenated
    offsets : numpy.ndarray of int64
        start of each individual's rows in `commands` (plus the end)
    num_constants, num_integers, num_variables : numpy.ndarray of int
        per individual: number of available constants, integers and
        input variables
    """
    # pylint: disable=import-outside-toplevel
    from ..expressions.agraph.pyagraph.operators import (
        CONSTANT,
        INTEGER,
        IS_ARITY_2_ARRAY,
        IS_TERMINAL_ARRAY,
        OPERATOR_NAMES,
        VARIABLE,
    )

    if commands.shape[0] == 0:
        return
    owner = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    rows = np.arange(commands.shape[0]) - offsets[owner]
    operators = commands[:, 0]
    known = np.zeros(256, dtype=bool)
    known[list(OPERATOR_NAMES)] = True
    if not np.all(known[operators]):
        raise CheckpointError("Checkpoint AGraph contains unknown operator IDs")

    params_1 = commands[:, 1].astype(np.int64)
    params_2 = commands[:, 2].astype(np.int64)
    is_terminal = IS_TERMINAL_ARRAY[operators]
    is_arity_2 = IS_ARITY_2_ARRAY[operators]
    if np.any(~is_terminal & (params_1 >= rows)) or np.any(
        is_arity_2 & (params_2 >= rows)
    ):
        raise CheckpointError("Checkpoint AGraph references a later or missing row")
    if np.any((operators == CONSTANT) & (params_1 >= num_constants[owner])):
        raise CheckpointError("Checkpoint AGraph references a missing constant")
    if np.any((operators == INTEGER) & (params_1 >= num_integers[owner])):
        raise CheckpointError("Checkpoint AGraph references a missing integer")
    if np.any((operators == VARIABLE) & (params_1 >= num_variables[owner])):
        raise CheckpointError(
            "Checkpoint AGraph references an input variable beyond the current "
            "optimizer's input dimension"
        )


# --------------------------------------------------------------------------- #
#  Shared optimizer components                                                 #
# --------------------------------------------------------------------------- #


def pack_hall_of_fame(hall_of_fame, prefix):
    """Pack a hall of fame (or Pareto front); keys are recomputed on load"""
    if hall_of_fame is None:
        return None, {}
    # pylint: disable=protected-access
    members_meta, arrays = pack_individuals(list(hall_of_fame), f"{prefix}.members")
    metadata = {
        "type": type_name(hall_of_fame),
        "max_size": hall_of_fame._max_size,
        "members": members_meta,
    }
    return metadata, arrays


def unpack_hall_of_fame(hall_of_fame, metadata, arrays, prefix, template,
                        input_dimension=None):
    """Validate a checkpointed hall of fame

    Returns
    -------
    callable :
        restores the contents into `hall_of_fame` (cannot fail)
    """
    if metadata is None or hall_of_fame is None:
        if (metadata is None) != (hall_of_fame is None):
            warn_if_different(
                "hall of fame", None if metadata is None else metadata.get("type"),
                type_name(hall_of_fame),
            )
        return hall_of_fame.clear if hall_of_fame is not None else lambda: None
    # pylint: disable=protected-access
    warn_if_different("hall of fame type", get_value(metadata, "type", str),
                      type_name(hall_of_fame))
    saved_max_size = get_value(metadata, "max_size", int, allow_none=True)
    warn_if_different("hall of fame size", saved_max_size, hall_of_fame._max_size)
    members_meta = get_value(metadata, "members", dict)
    members = unpack_individuals(members_meta, arrays, f"{prefix}.members", template,
                                 input_dimension)
    # Order with the current key function (as HallOfFame does); members it
    # would not admit (NaN key) are skipped and the configured size applies.
    try:
        keys = [float(hall_of_fame._key_func(member)) for member in members]
    except Exception as err:  # pylint: disable=broad-exception-caught
        raise CheckpointError(f"Cannot compute hall of fame keys: {err}") from err
    order = sorted((i for i, key in enumerate(keys) if not np.isnan(key)),
                   key=keys.__getitem__)
    if hall_of_fame._max_size is not None:
        order = order[:hall_of_fame._max_size]
    members = [members[i] for i in order]
    keys = [keys[i] for i in order]

    def restore():
        hall_of_fame.clear()
        hall_of_fame._keys.extend(keys)
        hall_of_fame._items.extend(members)

    return restore


def pack_diagnostics(diagnostics, prefix):
    """Pack EA diagnostics"""
    # pylint: disable=protected-access
    metadata = {
        "crossover_types": [str(t) for t in diagnostics._crossover_types],
        "mutation_types": [str(t) for t in diagnostics._mutation_types],
    }
    arrays = {
        f"{prefix}.crossover_stats": diagnostics._crossover_stats.astype(np.int64),
        f"{prefix}.mutation_stats": diagnostics._mutation_stats.astype(np.int64),
        f"{prefix}.cross_mut_stats": diagnostics._cross_mut_stats.astype(np.int64),
    }
    return metadata, arrays


def unpack_diagnostics(diagnostics, metadata, arrays, prefix):
    """Validate checkpointed EA diagnostics

    Returns
    -------
    callable :
        restores the statistics into `diagnostics` (cannot fail)
    """
    # pylint: disable=protected-access
    error_if_different("crossover types", get_value(metadata, "crossover_types", list),
                       [str(t) for t in diagnostics._crossover_types])
    error_if_different("mutation types", get_value(metadata, "mutation_types", list),
                       [str(t) for t in diagnostics._mutation_types])
    stats = {}
    for name in ("crossover_stats", "mutation_stats", "cross_mut_stats"):
        current = getattr(diagnostics, f"_{name}")
        key = f"{prefix}.{name}"
        saved = int_array(get_array(arrays, key, "iu", current.shape), key, minimum=0)
        stats[f"_{name}"] = saved.astype(current.dtype)

    def restore():
        for name, value in stats.items():
            setattr(diagnostics, name, value)

    return restore
