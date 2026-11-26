"""Names under which the saved manuscript runs recorded their arrays.

The hash lists in inputs/frozen/checksums/ (array_hashes_zero_memory.json and
array_hashes_nonsurvey.json) were written by the manuscript runs of 2026-11-18
to 2026-11-24, which named each computation by its former workflow name. This
table gives that name for each script that is checked against those lists.
"""

SAVED_RUN_NAMES = {
    "fig01_high_h_scaling": "high_h_scaling",
    "figSM07_high_h_clouds": "high_h_clouds",
    "compute_circles_h1p0514": "circles_h1p0514",
    "compute_tori_h1p0514": "tori_h1p0514",
    "text_c0_secondary_bracket": "c0_secondary_bracket",
    "fig03_master_bifurcation": "master_bifurcation",
    "fig07_chaotic_attractor_h1p06": "chaotic_attractor_h1p06",
    "fig08_second_doubling_cascade": "second_doubling_cascade",
    "figSM01_lyapunov_protocols": "lyapunov_protocols",
    "figSM08_epsilon_inside_atlas": "epsilon_inside_atlas",
    "figSM09_strange_attractor_gallery": "strange_attractor_gallery",
    "tabSM03_individual_lyapunov": "individual_lyapunov_table",
    "fig09_hessian_orientation_atlas": "hessian_orientation_atlas",
    "fig10_h_beta_atlas": "h_beta_atlas",
    "fig11_d2_coexistence": "d2_coexistence",
    "fig12_d4_d5": "d4_d5",
    "compute_adam_atlas": "adam_atlas",
    "compute_adam_gallery": "adam_gallery",
}


def saved_run_name(workflow_id):
    """The name of a script in the saved hash lists.

    Inputs
    ------
    workflow_id : str, the script name

    Outputs
    -------
    str, its former workflow name, the key in the saved hash lists.
    """
    return SAVED_RUN_NAMES[workflow_id]
