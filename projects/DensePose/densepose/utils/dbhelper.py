import builtins
from typing import Any, Dict


class EntrySelector:
    @staticmethod
    def from_string(spec: str) -> "EntrySelector":
        if spec == "*":
            return AllEntrySelector()
        return FieldEntrySelector(spec)


class AllEntrySelector(EntrySelector):
    SPECIFIER = "*"

    def __call__(self, entry):
        return True


class FieldEntrySelector(EntrySelector):
    """spec: comma-separated `<field>[:<type>]=<value>` or `<field>[:<type>]=<min>-<max>`;
    <type> names a builtin, str by default."""

    _SPEC_DELIM = ","
    _TYPE_DELIM = ":"
    _RANGE_DELIM = "-"
    _EQUAL = "="
    _ERROR_PREFIX = "Invalid field selector specifier"

    def __init__(self, spec: str):
        self._predicates = self._parse_specifier_into_predicates(spec)

    def __call__(self, entry: Dict[str, Any]):
        return all(predicate(entry) for predicate in self._predicates)

    def _parse_specifier_into_predicates(self, spec: str):
        return [self._parse_predicate(subspec) for subspec in spec.split(self._SPEC_DELIM)]

    def _parse_predicate(self, subspec):
        name_with_type, equal, value = subspec.partition(self._EQUAL)
        if not equal:
            self._parse_error(f'"{subspec}", should have format <field>=<value_or_range>!')
        if not name_with_type:
            self._parse_error(f'"{subspec}", field name is empty!')
        name, delim, typespec = name_with_type.partition(self._TYPE_DELIM)
        if delim and not name:
            self._parse_error(f'"{name_with_type}", field name is empty!')
        convert = getattr(builtins, typespec) if delim else str

        range_idx = value.find(self._RANGE_DELIM)
        if range_idx > 0:
            vmin, vmax = value[:range_idx], value[range_idx + 1 :]
            return lambda entry: entry[name] >= convert(vmin) and entry[name] <= convert(vmax)
        return lambda entry: entry[name] == convert(value)

    def _parse_error(self, msg):
        raise ValueError(f"{self._ERROR_PREFIX}: {msg}")
