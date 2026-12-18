"""Tests for source-finder CLI/config consistency.

Covers the four fixes in the sf-cli branch:
  1. -t/--threshold sets the DETECTION threshold for every finder
  2. the shipped config template exposes a CPU option for every finder
  3. default detection thresholds are matched across finders
  4. the dead -closest/--closest flag is gone
"""
import pathlib

import yaml

from aimfast import aimfast


TEMPLATE = pathlib.Path(aimfast.__file__).parent / "source_finder.yml"

# The key each finder uses for its DETECTION threshold, i.e. the level a source peak
# must exceed to be found at all. Note aegean's is seedclip, NOT floodclip: floodclip
# only grows an island around a peak already detected at seedclip.
DETECTION_KEY = {"pybdsf": "thresh_pix", "aegean": "seedclip", "breizorro": "threshold"}
CPU_KEY = {"pybdsf": "ncores", "aegean": "cores", "breizorro": "ncpu"}


def _template():
    with open(TEMPLATE) as fh:
        return yaml.safe_load(fh)


class TestThresholdMapping(object):
    """-t/--threshold must mean the same thing for every finder."""

    def test_threshold_sets_detection_key_for_each_finder(self):
        for finder, key in DETECTION_KEY.items():
            params, selected = aimfast.apply_sf_cli_overrides(
                _template(), sourcery=finder, threshold=7.0
            )
            assert selected == finder
            assert params[finder][key] == 7.0, (
                f"-t did not set {finder}'s detection threshold ({key})"
            )

    def test_threshold_does_not_touch_aegean_floodclip(self):
        """Regression: -t used to set floodclip, leaving detection at the default."""
        template = _template()
        original_floodclip = template["aegean"]["floodclip"]
        params, _ = aimfast.apply_sf_cli_overrides(
            template, sourcery="aegean", threshold=7.0
        )
        assert params["aegean"]["seedclip"] == 7.0
        assert params["aegean"]["floodclip"] == original_floodclip


class TestCoresDefault(object):
    """aegean's core count must stay unset unless a caller asks for one."""

    def test_template_leaves_aegean_cores_unset(self):
        """--cores changes the catalogue, so the template must not set a default."""
        assert _template()["aegean"]["cores"] is None

    def test_ncpu_still_reaches_aegean_when_asked(self):
        """Unset by default, but -j must still work for a caller who opts in."""
        params, _ = aimfast.apply_sf_cli_overrides(
            _template(), sourcery="aegean", ncpu=2
        )
        assert params["aegean"]["cores"] == 2


class TestFloodThresholdMapping(object):
    """-ft/--flood-threshold must set island growth, and only that."""

    # breizorro has no separate island-growth threshold, so it is absent here.
    FLOOD_KEY = {"pybdsf": "thresh_isl", "aegean": "floodclip"}

    def test_flood_threshold_sets_island_key_for_each_finder(self):
        for finder, key in self.FLOOD_KEY.items():
            params, selected = aimfast.apply_sf_cli_overrides(
                _template(), sourcery=finder, flood_threshold=3.0
            )
            assert selected == finder
            assert params[finder][key] == 3.0, (
                f"-ft did not set {finder}'s island-growth threshold ({key})"
            )

    def test_flood_threshold_does_not_touch_the_detection_key(self):
        """-ft and -t are separate knobs: neither may move the other."""
        for finder, flood_key in self.FLOOD_KEY.items():
            template = _template()
            original_detection = template[finder][DETECTION_KEY[finder]]
            params, _ = aimfast.apply_sf_cli_overrides(
                template, sourcery=finder, flood_threshold=3.0
            )
            assert params[finder][flood_key] == 3.0
            assert params[finder][DETECTION_KEY[finder]] == original_detection

    def test_threshold_and_flood_threshold_together(self):
        """The common case: seed at 4, flood at 3, in one call."""
        params, _ = aimfast.apply_sf_cli_overrides(
            _template(), sourcery="aegean", threshold=4.0, flood_threshold=3.0
        )
        assert params["aegean"]["seedclip"] == 4.0
        assert params["aegean"]["floodclip"] == 3.0

    def test_flood_threshold_left_unset_changes_nothing(self):
        template = _template()
        originals = {f: template[f][k] for f, k in self.FLOOD_KEY.items()}
        for finder in self.FLOOD_KEY:
            params, _ = aimfast.apply_sf_cli_overrides(
                _template(), sourcery=finder, threshold=9.0
            )
            assert params[finder][self.FLOOD_KEY[finder]] == originals[finder]

    def test_breizorro_is_untouched_by_flood_threshold(self):
        """breizorro has no island-growth threshold; -ft must not invent one."""
        params, _ = aimfast.apply_sf_cli_overrides(
            _template(), sourcery="breizorro", flood_threshold=3.0
        )
        assert "floodclip" not in params["breizorro"]
        assert "thresh_isl" not in params["breizorro"]


class TestCpuMapping(object):
    """-j/--ncpu must reach every finder, and be discoverable in the template."""

    def test_ncpu_sets_cpu_key_for_each_finder(self):
        for finder, key in CPU_KEY.items():
            params, _ = aimfast.apply_sf_cli_overrides(
                _template(), sourcery=finder, ncpu=1
            )
            assert params[finder][key] == 1

    def test_template_exposes_a_cpu_option_for_every_finder(self):
        """Regression: aegean had no cores key, so config runs silently used all cores."""
        template = _template()
        for finder, key in CPU_KEY.items():
            assert key in template[finder], (
                f"{finder} block of source_finder.yml has no {key} key, so the CPU "
                "count is not discoverable from the generated config"
            )


class TestMatchedDefaults(object):
    """A default multi-finder run must compare like with like."""

    def test_default_detection_thresholds_are_matched(self):
        """Regression: breizorro defaulted to 6 sigma against the others' 5."""
        template = _template()
        thresholds = {f: float(template[f][k]) for f, k in DETECTION_KEY.items()}
        assert len(set(thresholds.values())) == 1, (
            f"default detection thresholds differ across finders: {thresholds}"
        )


class TestClosestFlagRemoved(object):
    """The dead -closest flag is gone; closest-only matching stays enforced."""

    def test_cli_no_longer_advertises_closest(self):
        source = pathlib.Path(aimfast.__file__).read_text()
        assert '"-closest"' not in source
        assert "args.closest_only" not in source

    def test_compare_models_rejects_closest_only_kwarg(self):
        """The parameter is gone rather than silently ignored."""
        import inspect

        assert "closest_only" not in inspect.signature(aimfast.compare_models).parameters
