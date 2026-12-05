"""可视化绘图子包（与统计建模逻辑完全解耦）。"""

from .linear_plots import (
    plot_cross_correlation_heatmaps,
    plot_influence_diagnostics,
    plot_paired_cv_comparison,
    plot_residual_diagnostics,
)
from .nonlinear_plots import (
    plot_gamlss_diagnostics,
    plot_gamlss_scale_ratio,
    plot_gamlss_smooth_effects,
    plot_quantile_profiles,
    plot_robustness_summary,
)
from .shap_plots import (
    plot_shap_dependence,
    plot_shap_global_importance,
    plot_shap_interaction_matrix,
    plot_shap_waterfalls,
    plot_six_model_comparison,
)

__all__ = [
    "plot_residual_diagnostics",
    "plot_influence_diagnostics",
    "plot_cross_correlation_heatmaps",
    "plot_paired_cv_comparison",
    "plot_quantile_profiles",
    "plot_gamlss_smooth_effects",
    "plot_gamlss_scale_ratio",
    "plot_gamlss_diagnostics",
    "plot_robustness_summary",
    "plot_six_model_comparison",
    "plot_shap_global_importance",
    "plot_shap_dependence",
    "plot_shap_interaction_matrix",
    "plot_shap_waterfalls",
]
