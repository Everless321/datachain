import ast
import inspect
import types
import typing
from collections.abc import Callable, Generator, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace
from typing import (
    Annotated,
    Any,
    ForwardRef,
    Optional,
    Union,
    get_args,
    get_origin,
    get_type_hints,
)

from pydantic import BaseModel

from datachain.lib.data_model import (
    DataType,
    DataTypeNames,
    is_chain_type,
    unwrap_optional,
    validate_chain_type,
)
from datachain.lib.model_store import ModelStore
from datachain.lib.signal_schema import SignalSchema
from datachain.lib.udf import UDFBase, reject_var_params
from datachain.lib.utils import (
    AbstractUDF,
    DataChainParamsError,
    assert_unique_export_columns,
    callable_name,
    type_to_str,
)
from datachain.query.schema import DEFAULT_DELIMITER

_TYPE_ALIAS_TYPE = getattr(typing, "TypeAliasType", None)


def _unwrap_alias(anno: Any) -> Any:
    """Unwrap PEP 695 ``TypeAliasType`` and ``Annotated`` wrappers."""
    seen: set[int] = set()
    while id(anno) not in seen:
        seen.add(id(anno))
        if _TYPE_ALIAS_TYPE is not None and isinstance(anno, _TYPE_ALIAS_TYPE):
            anno = anno.__value__
            continue
        if get_origin(anno) is Annotated:
            anno = get_args(anno)[0]
            continue
        break
    return anno


def _execution_target(func: Any) -> Any:
    """Unwrap ``AbstractUDF.process``, ``functools.partial``, and callable
    instances down to the callable actually executed (without following
    ``__wrapped__``)."""
    target = func
    seen: set[int] = set()
    while id(target) not in seen:
        seen.add(id(target))
        if isinstance(target, AbstractUDF):
            target = target.process
            continue
        if isinstance(target, partial):
            target = target.func
            continue
        if (
            not inspect.isroutine(target)
            and not isinstance(target, type)
            and callable(target)
        ):
            target = target.__call__
            continue
        return target
    return target


def _unwrap_callable(func: Any) -> Any:
    """Unwrap decorators, ``functools.partial``, ``AbstractUDF.process``,
    and callable instances down to the underlying routine or type."""
    target = func
    seen: set[int] = set()
    while id(target) not in seen:
        seen.add(id(target))
        if isinstance(target, AbstractUDF):
            target = target.process
            continue
        try:
            unwrapped = inspect.unwrap(target)
        except ValueError:
            return target
        if isinstance(unwrapped, partial):
            target = unwrapped.func
            continue
        if (
            not inspect.isroutine(unwrapped)
            and not isinstance(unwrapped, type)
            and callable(unwrapped)
        ):
            target = unwrapped.__call__
            continue
        return unwrapped
    return target


def _try_resolve_in_namespace(anno: Any, namespace: dict[str, Any]) -> Any:
    try:
        resolved = get_type_hints(
            SimpleNamespace(__annotations__={"value": anno}), globalns=namespace
        )["value"]
        return None if isinstance(resolved, ForwardRef) else resolved
    except Exception:  # noqa: BLE001
        return None


def _resolve_annotation(anno: Any, func: Callable | UDFBase) -> Any:
    """Resolve one annotation using the callable's module namespace."""
    for candidate in (_execution_target(func), _unwrap_callable(func)):
        resolved = _try_resolve_in_namespace(
            anno, getattr(candidate, "__globals__", {})
        )
        if resolved is not None:
            return resolved
    return anno


def is_generator_callable(func: Any) -> bool:
    """Whether ``func`` (including ``partial``, ``UDF.process``, or callable
    instances) is a Python generator function."""
    return inspect.isgeneratorfunction(_execution_target(func))


def is_async_generator_callable(func: Any) -> bool:
    """Whether ``func`` (including ``partial``, ``UDF.process``, or callable
    instances) is a Python async generator function."""
    return inspect.isasyncgenfunction(_execution_target(func))


def is_iterator_annotation(anno: Any) -> bool:
    """Whether ``anno`` is an ``Iterator`` or ``Generator`` annotation."""
    if anno is inspect.Signature.empty:
        return False
    anno = _unwrap_alias(anno)
    orig = get_origin(anno)
    cls = orig or anno
    if not inspect.isclass(cls):
        return False
    try:
        return issubclass(cls, Iterator) and not issubclass(cls, BaseModel)
    except TypeError:
        return False


def _contains_iterator_annotation(anno: Any) -> bool:
    anno = _unwrap_alias(anno)
    if is_iterator_annotation(anno):
        return True
    orig = get_origin(anno)
    if orig in (Union, types.UnionType):
        return any(_contains_iterator_annotation(arg) for arg in get_args(anno))
    if orig is tuple:
        return any(
            _contains_iterator_annotation(arg)
            for arg in get_args(anno)
            if arg is not Ellipsis
        )
    return False


def _ast_container_kind(node: ast.AST, func: Callable | UDFBase) -> str | None:
    kind: str | None = None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        sides = (node.left, node.right)
        if any(_ast_container_kind(s, func) == "iterator" for s in sides):
            kind = "iterator"
        return kind
    if not isinstance(node, ast.Subscript):
        return None
    outer = _resolve_annotation(ast.unparse(node.value), func)
    if outer is Annotated:
        if isinstance(node.slice, ast.Tuple) and node.slice.elts:
            kind = _ast_container_kind(node.slice.elts[0], func)
        return kind
    if outer is list or get_origin(outer) is list:
        return None if isinstance(node.slice, ast.Tuple) else "list"
    if is_iterator_annotation(outer):
        cls = get_origin(outer) or outer
        valid = not isinstance(node.slice, ast.Tuple) or (
            inspect.isclass(cls)
            and issubclass(cls, Generator)
            and len(node.slice.elts) == 3
        )
        return "iterator" if valid else None
    if outer in (Union, Optional, types.UnionType, tuple) or get_origin(outer) in (
        Union,
        types.UnionType,
        tuple,
    ):
        elts = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        if any(_ast_container_kind(e, func) == "iterator" for e in elts):
            kind = "iterator"
    return kind


def _unresolved_container_kind(anno: Any, func: Callable | UDFBase) -> str | None:
    """Classify an unresolved string/ForwardRef annotation's outer container
    (``"list"`` or ``"iterator"``) without requiring element types to resolve."""
    if isinstance(anno, ForwardRef):
        expr = anno.__forward_arg__
    elif isinstance(anno, str):
        expr = anno
    else:
        return None
    try:
        node = ast.parse(expr.strip(), mode="eval").body
    except SyntaxError:
        return None
    return _ast_container_kind(node, func)


def resolved_return_annotation(func: Any, sign: inspect.Signature | None = None) -> Any:
    """Return a callable's resolved return annotation, unwrapping type aliases and
    preferring a wrapper's own return annotation over ``__wrapped__``."""
    target = func.process if isinstance(func, AbstractUDF) else func
    own_ret = inspect.signature(target, follow_wrapped=False).return_annotation
    raw_ret = (
        own_ret
        if own_ret is not inspect.Signature.empty
        else (sign or inspect.signature(target)).return_annotation
    )
    if raw_ret is inspect.Signature.empty:
        return inspect.Signature.empty
    return _unwrap_alias(_resolve_annotation(raw_ret, target))


def has_iterator_return_annotation(func: Any) -> bool:
    """Whether ``func`` declares an ``Iterator`` or ``Generator`` return type."""
    target = func.process if isinstance(func, AbstractUDF) else func
    if not callable(target):
        return False
    try:
        anno = inspect.signature(target, follow_wrapped=False).return_annotation
    except (ValueError, TypeError):
        return False
    if anno is inspect.Signature.empty:
        return False
    resolved = _resolve_annotation(anno, target)
    return (
        _contains_iterator_annotation(resolved)
        or _unresolved_container_kind(resolved, target) == "iterator"
    )


def _param_column_types(
    params: str | Sequence[str], annotations: dict[str, Any], batched: bool
) -> dict[str, Any]:
    # Match positional columns to annotations for batched UDF validation.
    columns = [params] if isinstance(params, str) else params
    resolved = dict.fromkeys(columns, Any)
    if batched:
        for column, anno in zip(columns, annotations.values(), strict=False):
            if anno is not inspect.Parameter.empty:
                resolved[column] = anno
    return resolved


class UdfSignatureError(DataChainParamsError):
    def __init__(self, chain: str, msg):
        suffix = f"(dataset '{chain}')" if chain else ""
        super().__init__(f"processor signature error{suffix}: {msg}")


@dataclass
class UdfSignature:  # noqa: PLW1641
    func: Callable | UDFBase
    params: dict[str, DataType | Any]
    output_schema: SignalSchema

    DEFAULT_RETURN_TYPE = str

    @staticmethod
    def _resolve_udf_func(
        chain: str,
        signal_map: dict[str, Callable],
        func: UDFBase | Callable | None,
    ) -> tuple[str | None, UDFBase | Callable]:
        keys = ", ".join(signal_map.keys())
        if len(signal_map) > 1:
            raise UdfSignatureError(
                chain,
                f"multiple signals '{keys}' are not supported in processors."
                " Chain multiple processors instead.",
            )
        if len(signal_map) == 1:
            if func is not None:
                raise UdfSignatureError(
                    chain,
                    (
                        "processor can't have signal "
                        f"'{keys}' with function '{callable_name(func)}'"
                    ),
                )
            return next(iter(signal_map.items()))
        if func is None:
            raise UdfSignatureError(chain, "user function is not defined")
        return None, func

    @classmethod
    def parse(
        cls,
        chain: str,
        signal_map: dict[str, Callable],
        func: UDFBase | Callable | None = None,
        params: str | Sequence[str] | None = None,
        output: DataType | Sequence[str] | dict[str, DataType] | None = None,
        is_generator: bool = True,
        is_batch_map: bool = False,
        is_flat_map: bool = False,
    ) -> "UdfSignature":
        signal_name, udf_func = cls._resolve_udf_func(chain, signal_map, func)

        if not isinstance(udf_func, UDFBase) and not callable(udf_func):
            raise UdfSignatureError(
                chain,
                f"UDF '{callable_name(udf_func)}' is not callable",
            )

        if is_flat_map and is_async_generator_callable(udf_func):
            raise UdfSignatureError(
                chain,
                f"function '{callable_name(udf_func)}' is an async generator "
                "function, which is not supported in flat_map(); use a synchronous "
                "generator or return list[T] instead.",
            )

        has_explicit_output_type = bool(output) and not isinstance(
            output, (str, Sequence)
        )
        (
            func_params_map_sign,
            func_outs_sign,
            is_iterator,
            has_return_annotation,
            check_output_arity,
        ) = cls._func_signature(
            chain,
            udf_func,
            is_batch_map=is_batch_map,
            is_flat_map=is_flat_map,
            ignore_return_annotation=is_batch_map and has_explicit_output_type,
            allow_bare_list=is_flat_map and has_explicit_output_type,
        )

        reject_var_params(
            udf_func,
            f"function '{callable_name(udf_func)}'",
            columns_explicit=params is not None,
        )

        # For generators/aggregators, users must return an Iterator/Generator
        # (or list[T] in flat_map()).
        # Previously, this validation only happened when `output` was not explicitly
        # provided, which allowed easy-to-miss return-shape bugs (e.g. returning a
        # tuple row instead of yielding it).
        if is_generator and has_return_annotation and not is_iterator:
            cls._validate_generator_return(
                chain, udf_func, func_outs_sign, is_flat_map=is_flat_map
            )

        udf_params: dict[str, DataType | Any] = {}
        if params is not None:
            udf_params = _param_column_types(params, func_params_map_sign, is_batch_map)
        elif func_params_map_sign:
            udf_params = {
                param: (
                    param_type if param_type is not inspect.Parameter.empty else Any
                )
                for param, param_type in func_params_map_sign.items()
            }

        if output:
            # Use the actual resolved function (udf_func) for clearer error messages
            udf_output_map = UdfSignature._validate_output(
                chain, signal_name, udf_func, func_outs_sign, output
            )
            if check_output_arity:
                UdfSignature._validate_generator_output_arity(
                    chain, udf_func, func_outs_sign, udf_output_map
                )
        else:
            if not func_outs_sign:
                raise UdfSignatureError(
                    chain,
                    f"outputs are not defined in function '{callable_name(udf_func)}'"
                    " hints or 'output'",
                )

            if not signal_name:
                raise UdfSignatureError(
                    chain,
                    "signal name is not specified."
                    " Define it as signal name 's1=func() or in 'output'",
                )

            if isinstance(func_outs_sign, tuple):
                udf_output_map = {
                    signal_name + f"_{num}": typ
                    for num, typ in enumerate(func_outs_sign)
                }
            else:
                udf_output_map = {signal_name: func_outs_sign[0]}

        for signal, anno in udf_output_map.items():
            UdfSignature._validate_type(chain, signal, anno)
        assert_unique_export_columns(
            [
                c.split(DEFAULT_DELIMITER)
                for c in SignalSchema(udf_output_map).db_signals()
            ],
            DEFAULT_DELIMITER,
        )

        return cls(
            func=udf_func,
            params=udf_params,
            output_schema=SignalSchema(udf_output_map),
        )

    @staticmethod
    def _validate_type(chain, signal: str, anno) -> None:
        validate_chain_type(anno)
        if not is_chain_type(anno):
            raise UdfSignatureError(
                chain,
                f"output type '{type_to_str(anno)}' of signal"
                f" '{signal}' is not supported."
                f" Please use DataModel types: {DataTypeNames}",
            )

    @staticmethod
    def _validate_output(chain, signal_name, func, func_outs_sign, output):
        if isinstance(output, str):
            output = [output]
        if isinstance(output, Sequence):
            if len(set(output)) != len(output):
                dup = next(k for k in output if output.count(k) > 1)
                raise UdfSignatureError(
                    chain,
                    f"duplicate output signal name {dup!r} in output={list(output)!r}",
                )
            if len(func_outs_sign) != len(output):
                raise UdfSignatureError(
                    chain,
                    (
                        f"length of outputs names ({len(output)}) and function "
                        f"'{callable_name(func)}' return type length "
                        f"({len(func_outs_sign)}) does not match"
                    ),
                )

            udf_output_map = dict(zip(output, func_outs_sign, strict=False))
        elif isinstance(output, dict):
            for key in output:
                if not isinstance(key, str):
                    raise UdfSignatureError(
                        chain,
                        f"output signal '{key}' has type '{type(key)}'"
                        " while 'str' is expected",
                    )
            udf_output_map = output
        else:
            # the reason first: otherwise a rejected type reads as a bad output shape
            validate_chain_type(output)
            if not is_chain_type(output):
                raise UdfSignatureError(
                    chain,
                    f"unknown output type: {output}. List of signals or dict of"
                    " signals to function are expected.",
                )
            if not signal_name:
                raise UdfSignatureError(
                    chain,
                    "signal name is not specified."
                    " Define it as signal name 's1=func' or in 'output'",
                )
            udf_output_map = {signal_name: output}
        return udf_output_map

    def __eq__(self, other) -> bool:
        return (
            self.func == other.func
            and self.params == other.params
            and self.output_schema.values == other.output_schema.values
        )

    @staticmethod
    def _validate_generator_output_arity(
        chain: str,
        func: Callable | UDFBase,
        func_outs_sign: Sequence[Any],
        udf_output_map: Mapping[str, Any],
    ) -> None:
        actual_n = len(udf_output_map)
        if isinstance(func_outs_sign, tuple):
            expected_n = len(func_outs_sign)
            if actual_n < expected_n:
                raise UdfSignatureError(
                    chain,
                    f"output specifies {actual_n} column(s), but function "
                    f"'{callable_name(func)}' returns tuples of {expected_n} values",
                )
            if actual_n > expected_n:
                last_inner, _ = unwrap_optional(func_outs_sign[-1])
                if not ModelStore.is_pydantic(last_inner):
                    raise UdfSignatureError(
                        chain,
                        f"output specifies {actual_n} columns, but function "
                        f"'{callable_name(func)}' returns tuples of {expected_n} "
                        "values",
                    )
        elif actual_n > 1:
            elem = func_outs_sign[0]
            elem_inner, _ = unwrap_optional(elem)
            if not ModelStore.is_pydantic(elem_inner):
                raise UdfSignatureError(
                    chain,
                    f"output specifies {actual_n} columns, but function "
                    f"'{callable_name(func)}' returns single element type "
                    f"'{type_to_str(elem)}'",
                )

    @staticmethod
    def _validate_generator_return(
        chain: str,
        udf_func: UDFBase | Callable,
        func_outs_sign: Sequence[type],
        *,
        is_flat_map: bool,
    ) -> None:
        reason = (
            "flat_map() because it returns a type that is not "
            "Iterator/Generator or list[T]"
            if is_flat_map
            else "generator/aggregator because it returns a type that is "
            "not Iterator/Generator"
        )
        raise UdfSignatureError(
            chain,
            f"function '{callable_name(udf_func)}' cannot be used in {reason}. "
            f"Instead, it returns '{func_outs_sign}'",
        )

    @staticmethod
    def _unwrap_iterator_return(
        chain: str,
        func: Callable | UDFBase,
        anno: Any,
    ) -> Any:
        args = get_args(anno)
        if len(args) == 0:
            # For Iterator / typing.Iterator without type args,
            # default to DEFAULT_RETURN_TYPE
            return UdfSignature.DEFAULT_RETURN_TYPE
        iter_cls = get_origin(anno) or anno
        # typing.Generator[T, S, R] has 3 args; allow that shape
        if len(args) > 1 and not (
            inspect.isclass(iter_cls)
            and issubclass(iter_cls, Generator)
            and len(args) == 3
        ):
            raise UdfSignatureError(
                chain,
                (
                    f"function '{callable_name(func)}' should return "
                    f"iterator with a single value while '{args}' are specified"
                ),
            )
        return args[0]

    @staticmethod
    def _unwrap_list_return(
        chain: str,
        func: Callable | UDFBase,
        anno: Any,
        *,
        allow_bare_list: bool,
    ) -> Any:
        args = get_args(anno)
        if len(args) == 0:
            if not allow_bare_list:
                raise UdfSignatureError(
                    chain,
                    f"flat_map() function {callable_name(func)!r} returns "
                    "unparameterized 'list'; annotate the element type as "
                    "list[T] (or Iterator[T]) or pass a type via output=",
                )
            return UdfSignature.DEFAULT_RETURN_TYPE
        if len(args) > 1:
            raise UdfSignatureError(
                chain,
                (
                    f"function '{callable_name(func)}' should return list with "
                    f"a single element type while '{args}' are specified"
                ),
            )
        return args[0]

    @staticmethod
    def _batch_map_error(chain: str, func: Callable | UDFBase, anno: Any) -> Any:
        raise UdfSignatureError(
            chain,
            f"batch_map() function {callable_name(func)!r} must return "
            f"list[T] or Iterator[T], where T describes one row; got {anno}. "
            "For embeddings, return list[list[float]]; "
            "use map() for scalar functions or output= "
            "to specify the output row type",
        )

    @classmethod
    def _parse_unresolved_return(
        cls,
        chain: str,
        func: Callable | UDFBase,
        anno: Any,
        *,
        is_batch_map: bool,
        is_flat_map: bool,
        allow_bare_list: bool,
    ) -> tuple[Sequence[type], bool]:
        if is_batch_map:
            cls._batch_map_error(chain, func, anno)
        container_kind = _unresolved_container_kind(anno, func)
        if is_flat_map and container_kind == "list":
            if not allow_bare_list:
                raise UdfSignatureError(
                    chain,
                    f"flat_map() function {callable_name(func)!r} has unresolved "
                    f"list return annotation {anno!r}; pass a concrete type via "
                    "output=",
                )
            return [UdfSignature.DEFAULT_RETURN_TYPE], True
        if container_kind == "iterator" and allow_bare_list:
            return [UdfSignature.DEFAULT_RETURN_TYPE], True
        return [anno], False

    @classmethod
    def _parse_return_annotation(
        cls,
        chain: str,
        func: Callable | UDFBase,
        anno: Any,
        *,
        is_batch_map: bool,
        is_flat_map: bool,
        allow_bare_list: bool,
    ) -> tuple[Sequence[type], bool, bool]:
        if anno == inspect.Signature.empty:
            return [UdfSignature.DEFAULT_RETURN_TYPE], False, False
        if isinstance(anno, (str, ForwardRef)):
            types_out, is_iter = cls._parse_unresolved_return(
                chain,
                func,
                anno,
                is_batch_map=is_batch_map,
                is_flat_map=is_flat_map,
                allow_bare_list=allow_bare_list,
            )
            return types_out, is_iter, False

        orig = get_origin(anno)
        is_iter_type = is_iterator_annotation(anno)
        is_list_type = anno is list or orig is list
        is_iterator = False
        known_elem_shape = False

        if is_batch_map and orig is list and get_args(anno):
            anno = _unwrap_alias(get_args(anno)[0])
        elif is_batch_map and not is_iter_type:
            cls._batch_map_error(chain, func, anno)
        elif is_flat_map and is_list_type:
            is_iterator = True
            raw_args = get_args(anno)
            anno = _unwrap_alias(
                cls._unwrap_list_return(
                    chain, func, anno, allow_bare_list=allow_bare_list
                )
            )
            if isinstance(anno, (str, ForwardRef)):
                if not allow_bare_list:
                    raise UdfSignatureError(
                        chain,
                        f"flat_map() function {callable_name(func)!r} has "
                        f"unresolved element annotation {anno!r}; pass a concrete "
                        "type via output=",
                    )
                anno = UdfSignature.DEFAULT_RETURN_TYPE
            elif raw_args:
                known_elem_shape = anno is not tuple and anno is not Any
        elif is_iter_type:
            is_iterator = True
            raw_args = get_args(anno)
            anno = _unwrap_alias(cls._unwrap_iterator_return(chain, func, anno))
            if raw_args:
                known_elem_shape = anno is not tuple and anno is not Any

        orig = get_origin(anno)
        if orig and orig is tuple:
            args = get_args(anno)
            if not args or Ellipsis in args:
                known_elem_shape = False
            output_types: Sequence[type] = tuple(_unwrap_alias(a) for a in args)
        else:
            output_types = [anno]

        if not output_types:
            return [UdfSignature.DEFAULT_RETURN_TYPE], is_iterator, False
        check_arity = (
            is_flat_map
            and known_elem_shape
            and (is_list_type or isinstance(output_types, tuple))
        )
        return output_types, is_iterator, check_arity

    @classmethod
    def _func_signature(
        cls,
        chain: str,
        udf_func: Callable | UDFBase,
        is_batch_map: bool = False,
        ignore_return_annotation: bool = False,
        is_flat_map: bool = False,
        allow_bare_list: bool = False,
    ) -> tuple[dict[str, type], Sequence[type], bool, bool, bool]:
        if isinstance(udf_func, AbstractUDF):
            func = udf_func.process  # type: ignore[unreachable]
        else:
            func = udf_func

        sign = inspect.signature(func)
        input_map = {
            prm.name: _resolve_annotation(prm.annotation, func)
            for prm in sign.parameters.values()
        }
        anno = (
            inspect.Signature.empty
            if ignore_return_annotation
            else resolved_return_annotation(func, sign)
        )
        has_return_annotation = anno != inspect.Signature.empty
        output_types, is_iterator, check_output_arity = cls._parse_return_annotation(
            chain,
            func,
            anno,
            is_batch_map=is_batch_map,
            is_flat_map=is_flat_map,
            allow_bare_list=allow_bare_list,
        )
        return (
            input_map,
            output_types,
            is_iterator,
            has_return_annotation,
            check_output_arity,
        )
