"""
certgen -- design and reporting of evaluations of generative models based on
the 2-Wasserstein distance.

Main entry points
-----------------
Testing a generator against data
  permutation_test, same_law_test   exact pooled permutation test
  minimum_detectable_shift          what a test at size n can detect
  equivalence_test, plugin_upper_bound
                                    closeness on the scale of the laws
  potential_variance_bound, cantelli_upper_bound
                                    a variance bound and an upper bound for
                                    W2 valid at every sample size
  bounded_upper_bound, bounded_equivalence_test
                                    finite-sample versions for laws on a
                                    set of known diameter
  leakage_test                      exact rank test for copied rows
Comparing generators
  paired_pilot, required_n_for_difference, required_n_for_study
                                    variance-based sample-size rule
  w2_squared_multiple, real_rows_saving
                                    several generated rows per real row
  paired_correction_se, required_runs
                                    the error of the estimated correction, and
                                    the training runs a difference takes
Reporting
  evaluate                          permutation test, debiased squared-scale
                                    score against T0/T1/T2, interval for
                                    W2(P, Q), relative floor and
                                    scale ratio, leakage
  corrected_distance_profile        the debiasing check: the corrected
                                    distance at several sizes, its drift
The same-law distance
  null_moments                      phi2(n), its unconditional spread, tau,
                                    lambda_max; the scalar-affine predictions
  resolution_floor, fit_floor_law   the floor and its power law
  required_n                        size at which the floor reaches a level
Certificates
  certification_limit, direct_floor_ratio, plan_pullback, plan_pullback_direct

Command line: ``python -m certgen --help``.
"""
from .discrepancy import (DIMENSION_GOVERNED_RATE, DISCREPANCIES,
                          FLOOR_IS_POSITIVE, clt_variance, energy_distance,
                          energy_unbiased, get_discrepancy, mmd2_unbiased,
                          mmd_rbf, pooled_sinkhorn_eps, potential_variance_bound,
                          sinkhorn_divergence, sliced_w2, w2_distance, w2_duals,
                          w2_exact, w2_squared, w2_squared_multiple)
from .baselines import (BASELINES, Standardizer, baseline_gaussian,
                        baseline_marginals, baseline_mean, baseline_self,
                        get_baseline)
from .encoding import NormalScoreTransformer, top_row_variance_share
from .moments import (NullMoments, affine_d2, affine_statistics, affine_w2sq,
                      dilation_optimum, measurement_bracket, null_moments,
                      same_law_blocks)
from .inference import (PermutationResult, boundary_sd, bounded_equivalence_test,
                        bounded_margin, bounded_upper_bound, cantelli_upper_bound,
                        correction_se_geometric,
                        equivalence_test, minimum_detectable_shift,
                        minimum_establishable_margin, observed_sd, permutation_test,
                        plugin_upper_bound, same_law_test)
from .comparison import (PairedPilot, mdd_at, paired_correction_se, paired_pilot,
                         real_rows_saving, required_n_for_difference,
                         required_n_for_study, required_runs, t1_sampler,
                         tail_diagnostic)
from .leakage import (HoldoutReport, LeakageReport, holdout_test, leakage_check,
                      leakage_test)
from .floor import FloorReport, resolution_floor
from .design import (DISCRETE_RATE_EXPONENT, GATE_POWER_GRID_6PT,
                     GATE_REJECTION_ON_SMOOTH_LAWS, GATE_SIZE_6PT,
                     INTERVAL_LEVEL_CALIBRATION, FloorLaw,
                     combine_severity, fit_floor_law, floor_law_from_profile,
                     power_curve, required_n, required_n_sensitivity,
                     resolvable_effect, two_term_fit)
from .dimension import (D_IDENTIFIED_MIN, EXPONENT_SATURATION_TABLE,
                        HEAVY_TAIL_INDEX, RATE_REGIME_MIN_D, DimensionReport,
                        intrinsic_dimension, mle_dimension, tail_index_hill,
                        tie_fraction, twonn_dimension, wasserstein_dimension)
from .latent import (D_HAT_CALIBRATION, FLOOR_RATIO, TABULATED_N,
                     TWO_SAMPLE_VS_ONE_SAMPLE, PPCReport, certification_limit,
                     direct_floor_ratio, floor_ratio, floor_ratio_measured,
                     measured_to_nominal, nominal_to_measured, plan_pullback,
                     plan_pullback_direct, vacuity_margin)
from .report import (COMPLEXITY_FLAG, SCALE_FLAG, CorrectedProfile,
                     EvaluationReport, corrected_distance_profile, debias,
                     evaluate, leakage_reading, total_variance)
from . import data

__version__ = "5.3.3"
__all__ = [
    "DISCREPANCIES", "FLOOR_IS_POSITIVE", "DIMENSION_GOVERNED_RATE",
    "w2_exact", "w2_distance", "w2_squared", "w2_squared_multiple", "w2_duals",
    "clt_variance", "potential_variance_bound", "energy_distance",
    "energy_unbiased", "mmd_rbf", "mmd2_unbiased", "sliced_w2",
    "sinkhorn_divergence", "pooled_sinkhorn_eps", "get_discrepancy",
    "BASELINES", "Standardizer", "baseline_mean", "baseline_marginals",
    "baseline_gaussian", "baseline_self", "get_baseline",
    "NormalScoreTransformer", "top_row_variance_share",
    "NullMoments", "null_moments", "same_law_blocks", "affine_statistics",
    "affine_d2", "affine_w2sq", "measurement_bracket", "dilation_optimum",
    "PermutationResult", "permutation_test", "same_law_test",
    "minimum_detectable_shift", "minimum_establishable_margin",
    "equivalence_test", "correction_se_geometric", "boundary_sd", "observed_sd",
    "plugin_upper_bound", "cantelli_upper_bound", "bounded_margin", "bounded_upper_bound",
    "bounded_equivalence_test",
    "PairedPilot", "paired_pilot", "mdd_at", "required_n_for_difference",
    "real_rows_saving", "paired_correction_se", "required_n_for_study",
    "required_runs",
    "t1_sampler", "tail_diagnostic",
    "LeakageReport", "leakage_test", "leakage_check", "HoldoutReport", "holdout_test",
    "FloorReport", "resolution_floor",
    "FloorLaw", "fit_floor_law", "floor_law_from_profile", "required_n",
    "resolvable_effect", "power_curve",
    "required_n_sensitivity", "combine_severity", "two_term_fit",
    "GATE_SIZE_6PT", "GATE_REJECTION_ON_SMOOTH_LAWS", "GATE_POWER_GRID_6PT",
    "INTERVAL_LEVEL_CALIBRATION",
    "DISCRETE_RATE_EXPONENT",
    "DimensionReport", "intrinsic_dimension", "wasserstein_dimension",
    "twonn_dimension", "mle_dimension", "tie_fraction", "tail_index_hill",
    "D_IDENTIFIED_MIN", "RATE_REGIME_MIN_D", "EXPONENT_SATURATION_TABLE",
    "HEAVY_TAIL_INDEX",
    "PPCReport", "plan_pullback", "plan_pullback_direct", "FLOOR_RATIO",
    "D_HAT_CALIBRATION", "TABULATED_N", "TWO_SAMPLE_VS_ONE_SAMPLE",
    "floor_ratio", "floor_ratio_measured", "nominal_to_measured",
    "measured_to_nominal", "vacuity_margin", "certification_limit",
    "direct_floor_ratio",
    "EvaluationReport", "evaluate", "debias", "leakage_reading",
    "total_variance", "CorrectedProfile", "corrected_distance_profile",
    "SCALE_FLAG", "COMPLEXITY_FLAG",
    "data", "__version__",
]


def __getattr__(name):
    """Names removed in 4.0.0 raise an error that names their replacement."""
    from . import design
    if name in design._REMOVED:
        raise AttributeError(design._REMOVED[name])
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
