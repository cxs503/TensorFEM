"""TensorFEM public API."""
from .model import TrussModel
from .solvers import StaticResult, solve_linear_static
from .frame2d import FrameModel, FrameResult, solve_frame_static
from .continuum import ContinuumModel, ContinuumResult, solve_continuum
from .modal import ModalResult, cantilever_beam_modes, solve_modes
from .timoshenko_beam_modal import (
    TimoshenkoBeamSection as TimoshenkoBeamSection,
    cantilever_timoshenko_modes as cantilever_timoshenko_modes,
    exact_simply_supported_timoshenko_angular_frequencies as exact_simply_supported_timoshenko_angular_frequencies,
    simply_supported_timoshenko_modes as simply_supported_timoshenko_modes,
)
from .buckling import BucklingResult, pinned_pinned_column_buckling, solve_linear_buckling
from .structural_verification import (
    solve_cantilever_udl as solve_cantilever_udl,
    kirchhoff_ss_plate_uniform_load as kirchhoff_ss_plate_uniform_load,
    cantilever_modal_ladder as cantilever_modal_ladder,
    euler_bernoulli_cantilever_tip as euler_bernoulli_cantilever_tip,
    PLATE_ALPHA_TIMOSHENKO as PLATE_ALPHA_TIMOSHENKO,
)
from .benchmark_registry import BenchmarkEvidence, run_registered_benchmarks, verification_report
from .sparse_core import (
    DofManager, MPC, IterativeResult, SparseStaticResult, assemble_coo,
    conjugate_gradient, solve_sparse_static,
)
from .modeldb import ModelDB, ElementBlock, Material, Section
from .nonlinear_step import (
    NonlinearConvergenceError, StepState, solve_adaptive,
    save_checkpoint, load_checkpoint,
)
from .thermal import (
    ThermalModel, ThermalHarmonicResult, ThermalTransientResult, ThermoelasticBarResult,
    apply_thermal_temperature_jump, thermal_element_edge_power, thermal_contact_pair_power, thermal_contact_pair_harmonic_cycle_heat, thermal_contact_pair_harmonic_cycle_duration, thermal_contact_pair_harmonic_reversal_times, thermal_contact_pair_heat_steps, thermal_contact_pair_directional_heat, thermal_contact_pair_directional_duration, thermal_contact_edge_power, thermal_contact_edge_directional_power, thermal_contact_edge_directional_heat, thermal_contact_edge_harmonic_cycle_heat, thermal_contact_edge_biased_cycle_heat, thermal_contact_edge_line_power_density, thermal_contact_edge_entropy_production_density, thermal_contact_edge_entropy_production, thermal_contact_edge_entropy_steps, thermal_contact_edge_heat_steps, thermal_contact_edge_low_frequency_power, recover_linear_edge_flux, recover_q4_boundary_power, recover_q4_patch_boundary_power, thermal_element_nodal_power, thermal_element_nodal_heat_steps, thermal_element_section_power, thermal_element_flux, thermal_volume_mean_flux, thermal_volume_mean_heat_steps, solve_steady_thermal, solve_harmonic_thermal, solve_low_frequency_thermal, solve_transient_thermal, solve_thermoelastic_bar,
)
from .explicit_dynamics import ExplicitResult, central_difference, critical_time_step
from .solid_plasticity import Tet4J2Model, PlasticSolidState, solve_load_steps
from .j2_elastoplasticity import (
    J2Material, J2Return, radial_return, return_map_residuals,
    uniaxial_stress_path, pure_shear_yield_point, verify_minimum_surface,
)
from .quadratic_solid import Tet10Model, solve_tet10
from .hex20 import (
    Hex20Model, solve_hex20, solve_hex20_sparse, assemble_hex20_stiffness_sparse,
    hex20_mass, hex20_lumped_mass,
    hex20_mass_totals, assemble_hex20_mass, hex_gauss_rule,
)
from .finite_sliding_contact import (
    PolylineProjection, FrictionState, ContactUpdate,
    project_point_to_polyline, update_node_polyline_contact,
)
from .sparse_advanced import gmres, jacobi_inverse, solve_multiple_rhs
from .coupled_nonlinear import PlasticBarContact, coupled_bar_contact_problem
from .domain_decomposition import Subdomain, AdditiveSchwarz, solve_schwarz
from .contact3d import (
    FacetProjection, Contact3DState, Contact3DUpdate,
    project_point_to_facets, update_node_facet_contact, update_contact_nodes,
)
from .mesh_pipeline import MeshReport, diagnose_model, read_gmsh, convert_model
from .mesh_quality import (
    ElementQuality, MeshQualityReport,
    compute_aspect_ratio, compute_skew, compute_non_orthogonality,
    compute_jacobian, compute_volume,
    check_watertight_and_manifold, check_orientation,
    evaluate_mesh_quality, evaluate_modeldb_quality,
)
from .corotational_shell import (
    CorotationalState, axis_angle, corotational_cylindrical_shell4,
    cylindrical_nodes,
)
from .coupled_3d_demo import (
    Coupled3DModel, Coupled3DState, Coupled3DResponse,
    default_coupled_3d_model, coupled_3d_problem, coupled_3d_response,
    monotonic_reference_displacement,
)
from .structural_grid_benchmark import (
    GridBenchmarkResult, grid_spring_stiffness, analytical_mode,
    manufactured_solution, run_grid_benchmark,
)
from .global_plasticity import GlobalPlasticResult, solve_tet4_j2_path
from .surface_contact3d import (
    SurfaceContactState, SurfaceContactUpdate, HertzReference,
    tributary_areas, initial_surface_contact_state, update_surface_contact,
    hertz_sphere_halfspace_reference, integrate_hertz_pressure,
)
from .shell_consistent import (
    ShellTangentResult, rotation_matrix_from_vector, shell_energy,
    consistent_internal_force_tangent,
)
from .finite_strain_elasticity import (
    FiniteStrainTet4Model, FiniteElasticResult, neo_hookean_response,
    assemble_finite_tet4, solve_finite_elastic_path,
)
from .thick_cylinder_3d import (
    CylinderQualification, LameCylinderReference, field_errors, qualify_thick_cylinder,
    quarter_cylinder_mesh, solve_thick_cylinder, stress_in_cylindrical_frame,
)
from .hertz_axisymmetric import (
    AxisymmetricHertzResult, hertz_reference, axisymmetric_mesh,
    solve_axisymmetric_hertz,
)
from .shell_nonlinear_step import (
    CylindricalShellMesh, ShellIncrement, ShellStepResult,
    assemble_shell, solve_shell_step, write_shell_checkpoint,
    read_shell_checkpoint,
)
from .finite_strain_plasticity import (
    MultiplicativeJ2State, FinitePlasticState, FinitePlasticResult,
    update_multiplicative_j2, assemble_finite_plastic,
    solve_finite_plastic_path,
)
from .mortar_contact3d import (
    MortarContactResult, MortarContactAssembly, integrate_mortar_contact,
    assemble_mortar_contact, self_contact_candidates,
)
from .pinched_cylinder import (
    PinchedCylinderResult, pinched_cylinder_model,
    solve_pinched_cylinder_linear, solve_pinched_cylinder_nonlinear,
)
from .nonproportional_plasticity import (
    AdaptiveFiniteJ2State, AdaptiveUpdate, virgin_adaptive_state,
    integrate_adaptive, integrate_path, richardson_algorithmic_tangent,
    fixed_substep_reference,
)
from .frictional_mortar import (
    MortarPointState, FrictionalMortarState, FrictionalMortarResult,
    FrictionalMortarAssembly,
    SymmetricFrictionalMortarState, SymmetricFrictionalMortarResult,
    SymmetricFrictionalMortarAssembly,
    SelfContactResult, initial_frictional_mortar_state,
    initial_symmetric_frictional_mortar_state,
    update_frictional_mortar, assemble_frictional_mortar,
    assemble_symmetric_frictional_mortar, update_self_contact,
)
from .frictional_surface_path import (
    FrictionalSurfaceState, FrictionalSurfaceLoad, FrictionalSurfaceStep,
    initial_frictional_surface_state, solve_frictional_surface_path,
    run_frictional_surface_path_qualification,
    run_frictional_surface_mesh_qualification,
)
from .finite_strain_contact3d import (
    FiniteStrainContactModel, FiniteStrainContactStep,
    FiniteStrainFrictionState, FiniteStrainFrictionStep,
    build_two_block_contact, build_curved_nonmatching_two_block_contact,
    balanced_face_load,
    solve_finite_strain_contact_path, initial_finite_strain_friction_state,
    solve_finite_strain_friction_path, solve_finite_strain_friction_adaptive_path,
    run_curved_finite_strain_friction_qualification,
)
from .general_contact_qualification import qualify_general_contact3d
from .hertz_3d_fe import Hertz3DFEResult, solve_hertz_cap_block
from .hertz_quarter_patch import (HertzQuarterPatch, HertzQuarterVolume,
    build_hertz_quarter_patch, build_hertz_quarter_volume, quarter_patch_quality)
from .spherical_shell import (
    HemisphereResult, projected_shell4_stiffness, hemisphere_with_hole,
)
from .adaptive_global_plasticity import (
    AdaptiveGlobalState, AdaptiveGlobalResult,
    assemble_adaptive_global, solve_adaptive_global_path,
)
from .self_contact_ccd import (
    CCDEvent, DynamicPairHistory, DynamicSelfContactState,
    DynamicSelfContactUpdate, vertex_triangle_ccd,
    swept_vertex_face_candidates, earliest_self_contact,
    update_dynamic_self_contact,
)
from .general_shell_nonlinear import (
    GeneralShellMesh, GeneralShellResult, general_shell_energy,
    general_shell_force_tangent, assemble_general_shell, solve_general_shell,
)
from .ad_plastic_tangent import ADMetrics, assemble_ad_global, benchmark_tangents
from .dynamic_contact_extended import (
    AmbiguousCoplanarContactError, EdgeEdgeEvent, UnifiedEvent, ImpactResult,
    edge_edge_ccd, spatial_hash_edge_pairs, earliest_edge_contacts,
    earliest_unified_contacts, coulomb_impact,
)
from .large_rotation_shell_benchmark import LargeRotationResult, pure_bending_shell
from .implicit_plastic_tangent import (
    smooth_spd_log, implicit_update, implicit_material_tangent,
    tet4_implicit_response,
)
from .multi_contact_impulse import (
    ContactConstraint, ContactImpulseHistory, MultiContactState,
    MultiContactResult, solve_multi_contact_impulses,
    build_vertex_face_manifold, constraints_from_unified_events,
)
from .arc_length import (
    ArcLengthPoint, ArcLengthResult, ArcLengthProblem,
    general_shell_arc_problem, solve_arc_length,
)
from .von_mises_arch import (
    ArchReference, arch_load, arch_limit_reference, trace_von_mises_arch,
)
from .hybrid_plastic_tangent import HybridMetrics, assemble_hybrid
from .rigid_contact_graph import (
    RigidContact, RigidImpulseHistory, RigidContactState, RigidContactResult,
    contact_islands, solve_rigid_contact_graph,
)
from .snapthrough_shell_qualification import (
    QualificationAudit, karatas_yuksel_ring_load_audit,
)
from .hybrid_global_solver import HybridGlobalResult, solve_hybrid_global_path
from .colored_contact_graph import (
    ColoredContactData, ColoredContactState, ColoredContactResult,
    prepare_colored_contacts, solve_colored_contacts,
)
from .follower_shell_load import (
    follower_pressure_force, follower_pressure_force_tangent,
    assemble_follower_pressure, general_shell_pressure_arc_problem,
)
from .substep_tape_tangent import (
    SubstepTape, RetapeRequired, build_tape, replay_tape,
    taped_material_tangent,
)
from .colored_frictional_contact import (
    ColoredFrictionState, ColoredFrictionResult,
    solve_colored_frictional_contacts,
)
from .contact_island_scheduler import (
    IslandJob, IslandExecution, IslandWorkerError,
    colored_island_jobs, deterministic_partitions, execute_island_jobs,
    serialize_jobs, deserialize_jobs, serialize_executions,
    deserialize_executions, available_execution_devices,
)
from .industrial_workflow import (
    ModelSpec, StepSpec, WorkflowSpec, WorkflowResult,
    deterministic_job_id, run_job, spec_from_json,
)
from .hemisphere_postprocess import (
    HemispherePost, build_hemisphere_post, write_hemisphere_json,
    read_hemisphere_json, write_hemisphere_vtk, write_hemisphere_markdown,
)
from .benchmark_cases import (
    Citation, ReferenceQuantity, BenchmarkCase, validate_case, case_hash,
    hemisphere_case, run_case, write_archive, read_archive,
    compare_archives, to_legacy_evidence,
)
from .project_workflow import (
    Project, ProjectModel, Material as ProjectMaterial, Section as ProjectSection,
    ProjectStep, Load, Constraint, OutputRequest,
    project_id, validate_project, run_project, project_from_json,
)
from .result_db import (
    ResultDB, write_result_db, read_result_db, query_result_nodes,
    iter_result_node_chunks, hemisphere_result_db,
)
from .shell_benchmark_suite import (
    scordelis_case, pinched_cylinder_case, pure_bending_case,
    classical_shell_cases, run_classical_shell_suite,
    write_suite, read_suite, compare_suites,
)
from .mesh_project import load_mesh_project, run_mesh_project
from .step_executor import (
    StepSpec as ExecutionStepSpec, StepResult, StepContext,
    ExecutionResult, StepExecutor, execution_result_db,
)
from .result_db_v2 import (
    FieldSpec, ResultFrame, ResultStep, HistorySeries, ResultDBv2,
    write_result_db_v2, read_result_db_v2, query_frame_field,
    query_history_series, migrate_v1, read_result_db_compatible,
)

from .cohesive3d import (
    BKCohesive3DLaw, Cohesive3DResponse, cohesive_hex8_quadrature,
    cohesive_shape_functions, mid_surface_frame, interface_area,
    cohesive_separations, cohesive_hex8_response, assemble_cohesive_interface,
)
from .ice_plate_flexural_limit import (
    IcePlateSolution, q4_shape_kinematics, quarter_disc_loads,
    principal_moments, surface_tensile_stress, foundation_reaction,
    characteristic_moment_per_load, solve_circular_patch,
    first_crack_load, failure_mode, nevel_moment_applicability,
)
from .ice_sheet_thermal_cracking import (
    IceSheetConfig, restrained_biaxial_stress, free_sheet_harmonic_is_stress_free,
    solve_ice_sheet_temperature, solve_ice_sheet_thermal_stress,
    uniform_temperature_bc, harmonic_temperature_bc, linear_temperature_bc,
    biaxial_restraint_dofs, edge_restraint_dofs, run_validation,
)
__version__ = "0.45.0"
__all__ = [
    "TrussModel", "StaticResult", "solve_linear_static",
    "FrameModel", "FrameResult", "solve_frame_static",
    "ContinuumModel", "ContinuumResult", "solve_continuum",
    "ModalResult", "cantilever_beam_modes", "solve_modes",
    "BucklingResult", "pinned_pinned_column_buckling", "solve_linear_buckling",
    "solve_cantilever_udl", "kirchhoff_ss_plate_uniform_load", "cantilever_modal_ladder",
    "euler_bernoulli_cantilever_tip", "PLATE_ALPHA_TIMOSHENKO",
    "BenchmarkEvidence", "run_registered_benchmarks", "verification_report",
    "DofManager", "MPC", "IterativeResult", "SparseStaticResult",
    "assemble_coo", "conjugate_gradient", "solve_sparse_static",
    "ModelDB", "ElementBlock", "Material", "Section",
    "NonlinearConvergenceError", "StepState", "solve_adaptive",
    "save_checkpoint", "load_checkpoint",
    "ThermalModel", "ThermalHarmonicResult", "ThermalTransientResult", "ThermoelasticBarResult",
    "apply_thermal_temperature_jump", "thermal_element_edge_power", "thermal_contact_pair_power", "thermal_contact_pair_harmonic_cycle_heat", "thermal_contact_pair_harmonic_cycle_duration", "thermal_contact_pair_harmonic_reversal_times", "thermal_contact_pair_heat_steps", "thermal_contact_pair_directional_heat", "thermal_contact_pair_directional_duration", "thermal_contact_edge_power", "thermal_contact_edge_directional_power", "thermal_contact_edge_directional_heat", "thermal_contact_edge_harmonic_cycle_heat", "thermal_contact_edge_biased_cycle_heat", "thermal_contact_edge_line_power_density", "thermal_contact_edge_entropy_production_density", "thermal_contact_edge_entropy_production", "thermal_contact_edge_entropy_steps", "thermal_contact_edge_heat_steps", "thermal_contact_edge_low_frequency_power", "recover_linear_edge_flux", "recover_q4_boundary_power", "recover_q4_patch_boundary_power", "thermal_element_nodal_power", "thermal_element_nodal_heat_steps", "thermal_element_section_power", "thermal_element_flux", "thermal_volume_mean_flux", "thermal_volume_mean_heat_steps", "solve_steady_thermal", "solve_harmonic_thermal", "solve_low_frequency_thermal", "solve_transient_thermal", "solve_thermoelastic_bar",
    "IceSheetConfig", "restrained_biaxial_stress", "free_sheet_harmonic_is_stress_free",
    "solve_ice_sheet_temperature", "solve_ice_sheet_thermal_stress",
    "uniform_temperature_bc", "harmonic_temperature_bc", "linear_temperature_bc",
    "biaxial_restraint_dofs", "edge_restraint_dofs", "run_validation",
    "IceSheetConfig", "restrained_biaxial_stress", "free_sheet_harmonic_is_stress_free",
    "solve_ice_sheet_temperature", "solve_ice_sheet_thermal_stress",
    "uniform_temperature_bc", "harmonic_temperature_bc", "linear_temperature_bc",
    "biaxial_restraint_dofs", "edge_restraint_dofs", "run_validation",
    "ExplicitResult", "central_difference", "critical_time_step",
    "Tet4J2Model", "PlasticSolidState", "solve_load_steps",
    "Tet10Model", "solve_tet10",
    "Hex20Model", "solve_hex20", "solve_hex20_sparse",
    "assemble_hex20_stiffness_sparse",
    "hex20_mass", "hex20_lumped_mass", "hex20_mass_totals", "assemble_hex20_mass", "hex_gauss_rule",
    "PolylineProjection", "FrictionState", "ContactUpdate",
    "project_point_to_polyline", "update_node_polyline_contact",
    "gmres", "jacobi_inverse", "solve_multiple_rhs",
    "PlasticBarContact", "coupled_bar_contact_problem",
    "Subdomain", "AdditiveSchwarz", "solve_schwarz",
    "FacetProjection", "Contact3DState", "Contact3DUpdate",
    "project_point_to_facets", "update_node_facet_contact", "update_contact_nodes",
    "MeshReport", "diagnose_model", "read_gmsh", "convert_model",
    "CorotationalState", "axis_angle", "corotational_cylindrical_shell4",
    "cylindrical_nodes",
    "Coupled3DModel", "Coupled3DState", "Coupled3DResponse",
    "default_coupled_3d_model", "coupled_3d_problem", "coupled_3d_response",
    "monotonic_reference_displacement",
    "GridBenchmarkResult", "grid_spring_stiffness", "analytical_mode",
    "manufactured_solution", "run_grid_benchmark",
    "GlobalPlasticResult", "solve_tet4_j2_path",
    "SurfaceContactState", "SurfaceContactUpdate", "HertzReference",
    "tributary_areas", "initial_surface_contact_state", "update_surface_contact",
    "hertz_sphere_halfspace_reference", "integrate_hertz_pressure",
    "ShellTangentResult", "rotation_matrix_from_vector", "shell_energy",
    "consistent_internal_force_tangent",
    "FiniteStrainTet4Model", "FiniteElasticResult", "neo_hookean_response",
    "assemble_finite_tet4", "solve_finite_elastic_path",
    "CylinderQualification", "LameCylinderReference", "field_errors",
    "qualify_thick_cylinder", "quarter_cylinder_mesh", "solve_thick_cylinder",
    "stress_in_cylindrical_frame",
    "AxisymmetricHertzResult", "hertz_reference", "axisymmetric_mesh",
    "solve_axisymmetric_hertz",
    "CylindricalShellMesh", "ShellIncrement", "ShellStepResult",
    "assemble_shell", "solve_shell_step", "write_shell_checkpoint",
    "read_shell_checkpoint",
    "MultiplicativeJ2State", "FinitePlasticState", "FinitePlasticResult",
    "update_multiplicative_j2", "assemble_finite_plastic",
    "solve_finite_plastic_path",
    "MortarContactResult", "MortarContactAssembly", "integrate_mortar_contact",
    "assemble_mortar_contact",
    "self_contact_candidates",
    "PinchedCylinderResult", "pinched_cylinder_model",
    "solve_pinched_cylinder_linear", "solve_pinched_cylinder_nonlinear",
    "AdaptiveFiniteJ2State", "AdaptiveUpdate", "virgin_adaptive_state",
    "integrate_adaptive", "integrate_path", "richardson_algorithmic_tangent",
    "fixed_substep_reference",
    "MortarPointState", "FrictionalMortarState", "FrictionalMortarResult",
    "FrictionalMortarAssembly", "SelfContactResult", "initial_frictional_mortar_state",
    "update_frictional_mortar", "assemble_frictional_mortar", "update_self_contact",
    "SymmetricFrictionalMortarState", "SymmetricFrictionalMortarResult",
    "SymmetricFrictionalMortarAssembly", "initial_symmetric_frictional_mortar_state",
    "assemble_symmetric_frictional_mortar",
    "FrictionalSurfaceState", "FrictionalSurfaceLoad", "FrictionalSurfaceStep",
    "initial_frictional_surface_state", "solve_frictional_surface_path",
    "run_frictional_surface_path_qualification",
    "run_frictional_surface_mesh_qualification",
    "FiniteStrainContactModel", "FiniteStrainContactStep",
    "FiniteStrainFrictionState", "FiniteStrainFrictionStep",
    "build_two_block_contact", "build_curved_nonmatching_two_block_contact",
    "balanced_face_load",
    "solve_finite_strain_contact_path", "initial_finite_strain_friction_state",
    "solve_finite_strain_friction_path", "solve_finite_strain_friction_adaptive_path",
    "run_curved_finite_strain_friction_qualification",
    "qualify_general_contact3d",
    "Hertz3DFEResult", "solve_hertz_cap_block",
    "HertzQuarterPatch", "HertzQuarterVolume", "build_hertz_quarter_patch",
    "build_hertz_quarter_volume", "quarter_patch_quality",
    "HemisphereResult", "projected_shell4_stiffness", "hemisphere_with_hole",
    "AdaptiveGlobalState", "AdaptiveGlobalResult",
    "assemble_adaptive_global", "solve_adaptive_global_path",
    "CCDEvent", "DynamicPairHistory", "DynamicSelfContactState",
    "DynamicSelfContactUpdate", "vertex_triangle_ccd",
    "swept_vertex_face_candidates", "earliest_self_contact",
    "update_dynamic_self_contact",
    "GeneralShellMesh", "GeneralShellResult", "general_shell_energy",
    "general_shell_force_tangent", "assemble_general_shell",
    "solve_general_shell",
    "ADMetrics", "assemble_ad_global", "benchmark_tangents",
    "AmbiguousCoplanarContactError", "EdgeEdgeEvent", "UnifiedEvent",
    "ImpactResult", "edge_edge_ccd", "spatial_hash_edge_pairs",
    "earliest_edge_contacts", "earliest_unified_contacts", "coulomb_impact",
    "LargeRotationResult", "pure_bending_shell",
    "smooth_spd_log", "implicit_update", "implicit_material_tangent",
    "tet4_implicit_response",
    "ContactConstraint", "ContactImpulseHistory", "MultiContactState",
    "MultiContactResult", "solve_multi_contact_impulses",
    "build_vertex_face_manifold", "constraints_from_unified_events",
    "ArcLengthPoint", "ArcLengthResult", "ArcLengthProblem",
    "general_shell_arc_problem", "solve_arc_length",
    "ArchReference", "arch_load", "arch_limit_reference",
    "trace_von_mises_arch",
    "HybridMetrics", "assemble_hybrid",
    "RigidContact", "RigidImpulseHistory", "RigidContactState",
    "RigidContactResult", "contact_islands", "solve_rigid_contact_graph",
    "QualificationAudit", "karatas_yuksel_ring_load_audit",
    "HybridGlobalResult", "solve_hybrid_global_path",
    "ColoredContactData", "ColoredContactState", "ColoredContactResult",
    "prepare_colored_contacts", "solve_colored_contacts",
    "follower_pressure_force", "follower_pressure_force_tangent",
    "assemble_follower_pressure", "general_shell_pressure_arc_problem",
    "SubstepTape", "RetapeRequired", "build_tape", "replay_tape",
    "taped_material_tangent",
    "ColoredFrictionState", "ColoredFrictionResult",
    "solve_colored_frictional_contacts",
    "IslandJob", "IslandExecution", "IslandWorkerError",
    "colored_island_jobs", "deterministic_partitions", "execute_island_jobs",
    "serialize_jobs", "deserialize_jobs", "serialize_executions",
    "deserialize_executions", "available_execution_devices",
    "ModelSpec", "StepSpec", "WorkflowSpec", "WorkflowResult",
    "deterministic_job_id", "run_job", "spec_from_json",
    "HemispherePost", "build_hemisphere_post", "write_hemisphere_json",
    "read_hemisphere_json", "write_hemisphere_vtk", "write_hemisphere_markdown",
    "Citation", "ReferenceQuantity", "BenchmarkCase", "validate_case",
    "case_hash", "hemisphere_case", "run_case", "write_archive",
    "read_archive", "compare_archives", "to_legacy_evidence",
    "Project", "ProjectModel", "ProjectMaterial", "ProjectSection",
    "ProjectStep", "Load", "Constraint", "OutputRequest",
    "project_id", "validate_project", "run_project", "project_from_json",
    "ResultDB", "write_result_db", "read_result_db", "query_result_nodes",
    "iter_result_node_chunks", "hemisphere_result_db",
    "scordelis_case", "pinched_cylinder_case", "pure_bending_case",
    "classical_shell_cases", "run_classical_shell_suite",
    "write_suite", "read_suite", "compare_suites",
    "load_mesh_project", "run_mesh_project",
    "ExecutionStepSpec", "StepResult", "StepContext", "ExecutionResult",
    "StepExecutor", "execution_result_db",
    "FieldSpec", "ResultFrame", "ResultStep", "HistorySeries", "ResultDBv2",
    "write_result_db_v2", "read_result_db_v2", "query_frame_field",
    "query_history_series", "migrate_v1", "read_result_db_compatible",
    "J2Material", "J2Return", "radial_return", "return_map_residuals",
    "uniaxial_stress_path", "pure_shear_yield_point", "verify_minimum_surface",
    "BKCohesive3DLaw", "Cohesive3DResponse", "cohesive_hex8_quadrature",
    "cohesive_shape_functions", "mid_surface_frame", "interface_area",
    "cohesive_separations", "cohesive_hex8_response", "assemble_cohesive_interface",
    "IcePlateSolution", "q4_shape_kinematics", "quarter_disc_loads",
    "principal_moments", "surface_tensile_stress", "foundation_reaction",
    "characteristic_moment_per_load", "solve_circular_patch",
    "first_crack_load", "failure_mode", "nevel_moment_applicability",
    "CookXvalResult", "run_cook_xval", "load_cook_xval_results",
    "generate_convergence_plot", "generate_error_plot",
]
from .cook_xval import (
    CookXvalResult,
    run_cook_xval,
    load_cook_xval_results,
    generate_convergence_plot,
    generate_error_plot,
)

# --- implicit IBM + Aitken relaxation (XVAL-FEM-IMPLICIT-IBM-AITKEN-RELAXATION) ---
from .ibm_aitken_implicit import (  # noqa: F401,E402
    IBMInterface, AitkenRelaxation, CorotationalBeam2D, LBMFluid2D,
    ImplicitIBMFSI, cantilever_free_vibration, solve as solve_ibm_aitken_fsi,
)

# --- CASE-FEM-HEAT-L2: steady heat conduction convergence ---
from .heat_conduction_l2 import (
    HeatConductionLevel as HeatConductionLevel,
    HeatConductionL2Result as HeatConductionL2Result,
    run_heat_conduction_l2 as run_heat_conduction_l2,
)

from .plate_patch_plastic_limit import (
    STEEL_GRADES,
    FlowStress,
    low_temperature_flow_stress,
    flow_stress_table,
    elastic_patch_plate,
    analytic_first_yield_pressure,
    plastic_moment,
    yield_line_patch_upper_bound,
    strip_lower_bound,
    patch_plate_mesh,
    patch_pressure_forces,
    surface_extrapolated_mises,
    PatchPath,
    PatchPathPoint,
    run_patch_plastic_path,
    plate_capacity_summary,
)

# --- GAP-ICE-GATE-POWER: information-content gate for ice-chain heave added mass ---
from .ice_gate_power import (
    GAP_SLUG,
    DEFAULT_TOL,
    DEFAULT_U_REL,
    DEFAULT_K,
    chain_particulars,
    declared_added_mass_per_length,
    section_added_mass_2d,
    deep_cylinder_check,
    validate_reference_routes,
    convergence_study,
    richardson_extrapolate,
    acceptance_limit,
    rejection_limit,
    decide,
    decide_naive,
    detection_power,
    detection_power_analytic,
    false_accept_probability,
    critical_deviation,
    meta_gate,
    gate_verdict,
)

# -- compute queue (FEAT-COMPUTE-QUEUE-UNIFIED) -------------------------------
from .compute_queue import (
    JobSpec as JobSpec,
    JobStatus as JobStatus,
    JobRecord as JobRecord,
    Placement as Placement,
    CapacityProbe as CapacityProbe,
    PlacementDecision as PlacementDecision,
    Scheduler as Scheduler,
    LocalRunner as LocalRunner,
    SSHRunner as SSHRunner,
    JobLedger as JobLedger,
    ComputeQueue as ComputeQueue,
    JobSubmissionError as JobSubmissionError,
    submit_job as submit_job,
    submit_cli as submit_cli,
    cluster_exec as cluster_exec,
    serialize_spec as serialize_spec,
    deserialize_spec as deserialize_spec,
    LOCAL_CORE_CAP as LOCAL_CORE_CAP,
    SCHEMA as SCHEMA,
)

# -- ice-grillage ultimate strength chain (GAP-PP-5) -------------------------
from .grillage_ice_ultimate import (
    MemberSection as MemberSection,
    GrillageGeometry as GrillageGeometry,
    CombinedLoadCase as CombinedLoadCase,
    plate_patch_response as plate_patch_response,
    beam_column_amplification_exact as beam_column_amplification_exact,
    beam_column_amplification_approx as beam_column_amplification_approx,
    beam_moment_centre_patch as beam_moment_centre_patch,
    frame_plastic_collapse_force as frame_plastic_collapse_force,
    johnson_ostenfeld as johnson_ostenfeld,
    stiffener_axial_capacity as stiffener_axial_capacity,
    system_load_shares as system_load_shares,
    grillage_utilisations as grillage_utilisations,
    ultimate_ice_pressure as ultimate_ice_pressure,
    panel_stress_ultimate_map as panel_stress_ultimate_map,
    write_ultimate_map as write_ultimate_map,
    ice_pressure_area_rule as ice_pressure_area_rule,
    case_study_geometry as case_study_geometry,
)
from .grillage_ice_rule_benchmark import (
    IACSPolarClassRule as IACSPolarClassRule,
    rule_plate_thickness as rule_plate_thickness,
    rule_stiffener_modulus as rule_stiffener_modulus,
    rule_frame_modulus as rule_frame_modulus,
    rule_design_pressure as rule_design_pressure,
    rule_benchmark_table as rule_benchmark_table,
    run_rule_benchmark as run_rule_benchmark,
    write_rule_benchmark as write_rule_benchmark,
)

# -- pointwise reference regression (XVAL-LBM-POINTWISE-REFERENCE-REGRESSION) --
from .pointwise_regression import (
    Tolerance as Tolerance,
    ProbeSample as ProbeSample,
    Snapshot as Snapshot,
    build_snapshot as build_snapshot,
    mesh_signature as mesh_signature,
    sample_nodes as sample_nodes,
    sample_element_centres as sample_element_centres,
    compare as compare_pointwise_snapshots,
    verify_directory as verify_pointwise_reference_store,
)


# -- sparse-observation body-force inversion (JOUR-DIFFLBM-L3-INVERSION) -------
from .body_force_inversion import (
    InversionOptions as InversionOptions,
    ModalBasis as ModalBasis,
    NodalBasis as NodalBasis,
    ObservationSet as ObservationSet,
    PlaneStressMesh as PlaneStressMesh,
    PlaneStressModel as PlaneStressModel,
    run_body_force_inversion as run_body_force_inversion,
)


# -- JOUR-DIFFLBM citation gate + Guo forcing (JOUR-DIFFLBM-REF-VERIFY) -------
# The verified bibliography of the JOUR-DIFFLBM fluid core and the forcing
# scheme its reference [3] points at.  ``audit_reference_source`` is the gate
# used by ``tensorfem lbm-ref-verify`` and by
# benchmarks/jour_difflbm_ref_verify.py; ``poiseuille_benchmark`` is the
# analytic check that makes the forcing citation code-backed.
from .lbm_references import (
    Reference as Reference,
    check_citation as check_citation_reference,
    audit_source as audit_reference_source,
    resolve_doi_live as resolve_doi_live,
    WITHDRAWN_DOIS as WITHDRAWN_DOIS,
    REFS as VERIFIED_REFERENCES,
)
from .lbm_forcing import (
    guo_source as guo_source,
    PoiseuilleConfig as PoiseuilleConfig,
    PoiseuilleLBM as PoiseuilleLBM,
    poiseuille_benchmark as poiseuille_benchmark,
    benchmark_passed as forcing_benchmark_passed,
)
