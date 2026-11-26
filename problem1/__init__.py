"""Problem 1: Joint Channel Calibration, Direct-Wave Suppression, and High-Precision Ranging."""

from .calibration import (
    calibrate_channels,
    evaluate_empty_field_reference,
    export_calibration_table_csv,
    make_stratified_split,
    raised_cosine_band_taper,
)
from .direct_wave import (
    build_direct_wave_model,
    evaluate_direct_wave_suppression,
    suppress_direct_wave_sub,
    suppress_direct_wave_svd,
)
from .pipeline import (
    align_mf_dw_gated,
    load_calibration_bundle,
    preprocess_group_signals,
    save_calibration_bundle,
)
from .ranging import (
    coherent_mirror_focusing,
    evaluate_ranging_suite,
    single_channel_ranging,
    wls_toa_ranging,
)

__all__ = [
    "align_mf_dw_gated",
    "build_direct_wave_model",
    "calibrate_channels",
    "coherent_mirror_focusing",
    "evaluate_direct_wave_suppression",
    "evaluate_empty_field_reference",
    "evaluate_ranging_suite",
    "export_calibration_table_csv",
    "load_calibration_bundle",
    "make_stratified_split",
    "preprocess_group_signals",
    "raised_cosine_band_taper",
    "save_calibration_bundle",
    "single_channel_ranging",
    "suppress_direct_wave_sub",
    "suppress_direct_wave_svd",
    "wls_toa_ranging",
]
