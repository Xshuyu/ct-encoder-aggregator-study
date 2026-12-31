from .paper_figures import (
    generate_figure_3a_from_history,
    generate_figure_3b_training_curves,
    generate_figure_3c_attention_evolution,
    generate_figure_4_kan_splines,
)

_INTERPRETABILITY_EXPORTS = {
    "CustomGradCAM",
    "create_summary_report",
    "dcm_to_rgb_image",
    "generate_patient_gradcam",
    "generate_gradcam_for_slice",
    "get_target_layer",
    "overlay_heatmap_on_image",
    "visualize_patient_attention",
    "visualize_patient_folder",
}


def __getattr__(name):
    if name in _INTERPRETABILITY_EXPORTS:
        from . import interpretability

        return getattr(interpretability, name)
    raise AttributeError(name)


__all__ = [
    "generate_figure_3a_from_history",
    "generate_figure_3b_training_curves",
    "generate_figure_3c_attention_evolution",
    "generate_figure_4_kan_splines",
    *_INTERPRETABILITY_EXPORTS,
]
