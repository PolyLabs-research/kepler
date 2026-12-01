"""
Kepler's classical core: fit, rank and predict closed-form laws with error bars.

    from kepler import fit, rank, predict

    fits = [fit(name, L, T, sigma=T_err) for name in ("logarithmic", "power", "linear")]
    ranking = rank(fits)
    T_hat, low, high = predict(ranking.best.fit, [48, 64, 96, 128])

Works on any (x, y) data; needs numpy, scipy and sympy only. The specialist
transformers (galileo_minimal/, the `models` extra) and the MCP server (the
`mcp` extra) are separate and optional.
"""
from kepler.constants import KNOWN, ConstantMatch, identify, identify_fit
from kepler.design import Separation, separation
from kepler.distributions import (
    DistributionComparison,
    DistributionFit,
    compare_distributions,
    find_xmin,
    fit_distribution,
    goodness_of_fit,
)
from kepler.fitting import (
    Fit,
    effective_sigma,
    fit,
    information,
    intervals,
    parse_skeleton,
    predict,
    predict_covariance,
)
from kepler.integer_laws import IntegerLaw, find_integer_laws
from kepler.invariants import Invariant, Invariants, find_invariants
from kepler.joint import GroupFit, Sharing, compare_sharing, fit_groups
from kepler.groups import (
    anchor_point,
    anchored_law,
    compare_sharing_runs,
    fit_group_runs,
    group_heldout_statistic,
    group_parts,
    sharing_verdict,
    stack_order,
    SharingVerdict,
)
from kepler.laws import FSS_LAWS, GROWTH_LAWS, LAWS, PROBABILITY_LAWS, TIME_LAWS, Law, get_law
from kepler.tallies import Tallies, covariance_parts, fit_tally, tally, tally_heldout_statistic
from kepler.replicates import ReplicateComparison, ReplicateFit, compare_replicates, fit_replicates
from kepler.runs import (
    HeldoutTest,
    Homogeneity,
    ScatterTrend,
    LackOfFit,
    Runs,
    fit_runs,
    heldout_statistic,
    varying_heldout_statistic,
    heldout_test,
    lack_of_fit,
    summarise,
    maritz_jarrett,
)
from kepler.ranking import MIN_R2, OCCAM_WINDOW, RankEntry, Ranking, bic, occam_order, rank

__version__ = "0.1.0"

__all__ = [
    "ConstantMatch",
    "DistributionComparison",
    "DistributionFit",
    "FSS_LAWS",
    "Fit",
    "GROWTH_LAWS",
    "GroupFit",
    "HeldoutTest",
    "Homogeneity",
    "ScatterTrend",
    "IntegerLaw",
    "Invariant",
    "Invariants",
    "KNOWN",
    "LackOfFit",
    "LAWS",
    "Law",
    "MIN_R2",
    "OCCAM_WINDOW",
    "PROBABILITY_LAWS",
    "RankEntry",
    "Ranking",
    "ReplicateComparison",
    "ReplicateFit",
    "Runs",
    "Separation",
    "Sharing",
    "TIME_LAWS",
    "Tallies",
    "bic",
    "compare_distributions",
    "compare_replicates",
    "compare_sharing",
    "covariance_parts",
    "effective_sigma",
    "find_integer_laws",
    "find_invariants",
    "find_xmin",
    "fit",
    "fit_distribution",
    "fit_groups",
    "fit_group_runs",
    "anchor_point",
    "anchored_law",
    "compare_sharing_runs",
    "group_heldout_statistic",
    "group_parts",
    "stack_order",
    "sharing_verdict",
    "SharingVerdict",
    "fit_replicates",
    "fit_runs",
    "fit_tally",
    "get_law",
    "goodness_of_fit",
    "heldout_statistic",
    "varying_heldout_statistic",
    "heldout_test",
    "identify",
    "identify_fit",
    "information",
    "intervals",
    "lack_of_fit",
    "occam_order",
    "parse_skeleton",
    "predict",
    "predict_covariance",
    "rank",
    "separation",
    "summarise",
    "maritz_jarrett",
    "tally",
    "tally_heldout_statistic",
]
