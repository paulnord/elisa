"""Explicit, fit-local selection of the experimental eclipse coverage backend."""
from elisa import settings
from elisa.base.error import raise_elisa_operation_input_error


def validate_visibility_backend(value: str) -> str:
    """Validate before synthesis; compact mode is currently serial-only."""
    if not isinstance(value, str) or value not in ("stock", "compact"):
        raise_elisa_operation_input_error(
            f"Unknown visibility_backend {value!r}; expected 'stock' or 'compact'.",
        )
    if value == "compact" and not serial_visibility():
        raise_elisa_operation_input_error(
            "visibility_backend='compact' currently requires NUMBER_OF_PROCESSES=1 "
            "and NUMBER_OF_MCMC_PROCESSES=1.",
        )
    return value


def serial_visibility() -> bool:
    """Recheck process settings at use, without mutating them."""
    return settings.NUMBER_OF_PROCESSES == settings.NUMBER_OF_MCMC_PROCESSES == 1


def compact_visibility_eligible(binary) -> bool:
    """Return whether a current binary proposal can use the guarded backend."""
    return (
        serial_visibility()
        and binary.eccentricity == 0
        and not binary.has_spots()
        and not binary.has_pulsations()
        and binary.morphology in ("detached", "semi-detached", "over-contact")
        and all(
            getattr(binary, component).synchronicity == 1
            for component in settings.BINARY_COUNTERPARTS
        )
    )
