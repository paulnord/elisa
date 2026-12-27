"""Public fit-local visibility backend contracts, with native blackbody synthesis."""
import pickle
from unittest.mock import patch

import numpy as np
import pytest

from elisa import BinarySystem, Observer, get_default_binary_definition, settings, units as u
from elisa.analytics import LCBinaryAnalyticsTask, LCData, RVBinaryAnalyticsTask
from elisa.base.error import ElisaOperationInputError
from elisa.binary_system.curves import c_managed, c_router
from tests.tests_analytics.fitting_helpers import lc_parameters, rv_problem

BAND = "Generic.Bessell.V"
BANDS = [BAND]
PHASES = np.array([0., .02, .49, .5, .51, .17, .02, .9])
LD = {component: {BAND: [.35], "bolometric": [.4]} for component in ("primary", "secondary")}


@pytest.fixture(autouse=True)
def serial_settings():
    with settings.override(
        NUMBER_OF_PROCESSES=1,
        NUMBER_OF_MCMC_PROCESSES=1,
        LIMB_DARKENING_LAW="linear",
        USE_SINGLE_LD_COEFFICIENTS=True,
    ):
        yield


def _model(kind="circular"):
    definition = get_default_binary_definition()
    definition["system"]["inclination"] = 86.
    for component in settings.BINARY_COUNTERPARTS:
        definition[component].update(
            atmosphere="bb", discretization_factor=10., limb_darkening_coefficients=LD[component],
        )
    if kind == "eccentric":
        definition["system"].update(eccentricity=.18, argument_of_periastron=38.)
    if kind == "spotted":
        definition["primary"]["spots"] = [{"longitude": 43., "latitude": 72., "angular_radius": 18.,
                                           "temperature_factor": .8}]
    return BinarySystem.from_json(definition)


def _problem():
    cfg, _ = lc_parameters()
    observed = Observer(passband=BANDS, system=_model()).observe.lc(phases=PHASES, normalize=True)[1]
    data = {BAND: LCData(x_data=PHASES, y_data=observed[BAND], y_err=np.full(len(PHASES), .01),
                        x_unit=u.dimensionless_unscaled, y_unit=u.dimensionless_unscaled)}
    return cfg, data


def _task(method):
    cfg, data = _problem()
    return LCBinaryAnalyticsTask(method, data=data, atmosphere_models={"primary": "bb", "secondary": "bb"},
                                limb_darkening_coefficients=LD), cfg


def _raw_equal(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()


@pytest.mark.parametrize("kind", ["circular", "eccentric", "spotted"])
def test_observer_backend_is_local_and_falls_back(kind):
    binary = _model(kind)
    orig = c_managed.compute_surface_coverage
    states = []
    prep = c_router.crv_utils.prep_surface_params

    def capture(*args, **kwargs):
        index = kwargs.get("_compact_index_state")
        area = kwargs.get("_projected_area_state")
        if index is not None:
            assert area is not None
            index.audit = area.audit = True
            states.append(index)
        else:
            assert "_compact_index_state" not in kwargs and "_projected_area_state" not in kwargs
        return orig(*args, **kwargs)

    def check_prep(*args, **kwargs):
        assert "_visibility_backend" not in kwargs
        return prep(*args, **kwargs)

    stock = Observer(passband=BANDS, system=binary)
    compact = Observer(passband=BANDS, system=binary, visibility_backend="compact")
    with patch.object(c_managed, "compute_surface_coverage", capture), patch.object(
        c_router.crv_utils, "prep_surface_params", check_prep,
    ):
        expected = stock.observe.lc(phases=PHASES, normalize=True)[1]
        assert not states
        actual = compact.observe.lc(phases=PHASES, normalize=True)[1]
        assert bool(states) == (kind == "circular")
        states.clear()
        repeat = stock.observe.lc(phases=PHASES, normalize=True)[1]
        assert not states
    _raw_equal(expected[BAND], actual[BAND])
    _raw_equal(expected[BAND], repeat[BAND])


@pytest.mark.parametrize("method", ["least_squares", "mcmc"])
def test_public_fit_rejects_invalid_or_parallel_compact(method):
    task, cfg = _task(method)
    with pytest.raises(ElisaOperationInputError, match="visibility_backend"):
        task.fit(cfg, visibility_backend="unknown")
    for key in ("NUMBER_OF_PROCESSES", "NUMBER_OF_MCMC_PROCESSES"):
        with settings.override(**{key: 2}), pytest.raises(ElisaOperationInputError, match="requires"):
            task.fit(cfg, visibility_backend="compact")


@pytest.mark.parametrize("method", ["least_squares", "mcmc"])
def test_public_fit_routes_backend_and_default_resets(method):
    task, cfg = _task(method)
    if method == "least_squares":
        options = {"max_nfev": 2}
    else:
        options = {"nwalkers": 6, "nsteps": 2, "burn_in": 1, "save": False,
                   "initial_state": np.random.default_rng(9).uniform(.4, .6, (6, 2))}
    np.random.seed(9)
    compact = task.fit(cfg, visibility_backend="compact", discretization=10., **options)
    fit = task.fit_cls.fit_method_instance
    assert fit.observer.visibility_backend == "compact"
    if method == "mcmc":
        compact_chain = fit.last_sampler.get_chain().copy()
        compact_log = fit.last_sampler.get_log_prob().copy()
    np.random.seed(9)
    stock = task.fit(cfg, discretization=10., **options)
    fit = task.fit_cls.fit_method_instance
    assert fit.observer.visibility_backend == "stock" and compact == stock
    if method == "mcmc":
        _raw_equal(compact_chain, fit.last_sampler.get_chain())
        _raw_equal(compact_log, fit.last_sampler.get_log_prob())


def test_adaptive_setup_keeps_backend_on_temporary_bolometric_observer():
    task, cfg = _task("least_squares")
    orig = Observer.lc
    selections = []

    def capture(observer, *args, **kwargs):
        if list(observer.passband) == ["bolometric"]:
            selections.append(observer.visibility_backend)
        return orig(observer, *args, **kwargs)

    with settings.override(MAX_CURVE_DATAPOINTS=80), patch.object(Observer, "lc", capture):
        compact = task.fit(cfg, visibility_backend="compact", samples="adaptive", interp_treshold=6, discretization=10., max_nfev=1)
        assert selections == ["compact"]
        grid = task.fit_cls.fit_method_instance.fit_xs.copy()
        selections.clear()
        stock = task.fit(cfg, samples="adaptive", interp_treshold=6, discretization=10., max_nfev=1)
        assert selections == ["stock"]
    assert compact == stock
    _raw_equal(grid, task.fit_cls.fit_method_instance.fit_xs)


@pytest.mark.parametrize("method", ["least_squares", "mcmc"])
def test_rv_task_rejects_visibility_backend(method):
    cfg, data = rv_problem()
    task = RVBinaryAnalyticsTask(method, data=data)
    with pytest.raises(ElisaOperationInputError, match="only to light-curve"):
        task.fit(cfg, visibility_backend="compact")


def test_observer_backend_pickle_and_legacy_state():
    observer = Observer(passband=BANDS, system=_model(), visibility_backend="compact")
    restored = pickle.loads(pickle.dumps(observer))  # noqa: S301 - self-generated test bytes
    assert restored.visibility_backend == "compact"
    del observer._visibility_backend  # emulate Observer state saved before this field existed
    restored = pickle.loads(pickle.dumps(observer))  # noqa: S301 - self-generated test bytes
    assert restored.visibility_backend == "stock"
