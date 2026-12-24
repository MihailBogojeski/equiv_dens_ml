# !/usr/bin/env python3
import glob
import os
import torch
import torch.nn as nn
from equiv_dens.nn.dft_network import DFTNetwork
from equiv_dens.nn.representation.spherical_harmonic import EquivariantSphericalHarmonics
from equiv_dens.nn.property_output.energy import SphericalHarmonicsEnergyNetwork,\
    SphericalLinearEnergyNetwork, RepresentationEnergyNetwork, SphericalHarmonicsEmbeddingEnergyNetwork
from equiv_dens.nn.property_output.density import DensityCoeffsNetwork, DFDensityCoeffs,\
    FreeAtomDensityCoeffs, DensityExpansion
from equiv_dens.nn.property_output.dipole_moment import DipoleMomentCalc, DipoleMomentIntorCalc
from equiv_dens.nn.modules.clebsch_gordan import ClebschGordanMatrix
from equiv_dens.nn.modules.cg_product import CGProduct
from equiv_dens.utils.orbitals import get_max_order
from equiv_dens.utils.scaling import UnitConversion, VarianceScaling
import equiv_dens.utils.base as utils
from equiv_dens.utils.grids import CubicalGrid
from equiv_dens.density_functionals.LDA import LDAFunctional

import numpy as np
import torch._dynamo

torch._dynamo.config.suppress_errors = True
torch.set_float32_matmul_precision('high')


def _scaling_std_recoverable(args, dataset) -> bool:
    """True when the training-set force std can be rebuilt at load time."""
    return bool(
        args.output_scaling
        and 'forces' in getattr(dataset, 'required_properties', [])
        and getattr(dataset, 'forces', None) is not None
    )


def _recover_scaling_std(model, force_scaling) -> None:
    """Copy a freshly computed std onto a checkpoint that predates the buffer."""
    with torch.no_grad():
        model.scaling.std.copy_(force_scaling.std)
    print(
        'recovered scaling.std={:.6g} from training-set forces'.format(
            float(model.scaling.std)
        )
    )


def _drop_placeholder_scaling_std(state_dict) -> None:
    """A state dict without an energy head was saved by a density-only phase, whose scaling.std is the placeholder 1."""
    if not any('property_models.energy' in key for key in state_dict):
        state_dict.pop('scaling.std', None)


def _is_fatal_missing_key(key: str, args) -> bool:
    """True when a missing state-dict key is a real load error.

    ``init_`` buffers are written after construction and are never checkpointed.
    ``integral_constraint`` is created only in ``density_fine_tuning`` (SI S1.3);
    ``load_state_dict(strict=False)`` initialises it to ones.
    """
    if getattr(args, 'ignore_missing_keywords', False):
        return False
    if 'init_' in key:
        return False
    if 'integral_constraint' in key:
        return False
    if args.df_weight > 0 and 'property_models.density' not in key:
        return True
    if args.density_weight > 0:
        if 'property_models.density' not in key and not (args.core_density_basis > 0) \
                and 'energy' not in key:
            return True
    return False


def _is_fatal_unexpected_key(key: str, args) -> bool:
    """True when an unexpected state-dict key is a real load error.

    Mirror of ``_is_fatal_missing_key`` for the opposite direction. A
    checkpoint that went through ``density_fine_tuning`` (SI S1.3) carries
    ``integral_constraint.integral_scale``, but that flag is set only
    transiently during that training phase and is never written to
    ``args.txt``. Reconstructing the model for evaluation therefore builds it
    without the constraint submodule, and the trained key comes back on the
    *unexpected* side of ``load_state_dict(strict=False)``. Treating a
    missing constraint key as recoverable but an unexpected one as fatal
    would make every fine-tuned checkpoint unloadable for eval while still
    being loadable for further training, so the same tolerance applies here.
    """
    if getattr(args, 'ignore_unexpected_keywords', False):
        return False
    if 'integral_constraint' in key:
        return False
    if args.density_weight + args.df_weight > 0 \
            and 'property_models.energy' not in key \
            and 'property_models.density.init_' not in key \
            and 'property_models.density.integral_scale' not in key \
            and 'property_models.density.softmax_norm' not in key \
            and 'property_models.core_density' not in key:
        return True
    if args.energy_weight + args.forces_weight > 0 and 'density' not in key:
        return True
    return False


def load_model(args, dataset, train=False):
    CGProduct.cpu_per_path = getattr(args, 'cpu_per_path_cg', False)
    use_gpu = args.use_gpu and torch.cuda.is_available()
    z_vals = dataset.atoms['atom_numbers']
    orders = args.order + args.order_en + (args.mixing_order or []) + (args.mixing_order_en or [])
    clebsch_gordan = ClebschGordanMatrix(order_max=max(orders + [get_max_order(dataset.orbital_basis_num)]))
    # print('args energy_unit_in', args.energy_unit_in)
    # print('args energy_unit_out', args.energy_unit_out)
    conversions_in = UnitConversion(
        en_conversion_func=getattr(utils, args.energy_unit_in + '_to_kcal'),
        dist_conversion_func=getattr(utils, args.distance_unit_in + '_to_angstrom'))
    conversions_out = UnitConversion(
        en_conversion_func=getattr(utils, 'kcal_to_' + args.energy_unit_out),
        dist_conversion_func=getattr(utils, 'angstrom_to_' + args.distance_unit_out))
    force_scaling = VarianceScaling()
    if args.output_scaling and 'forces' in dataset.required_properties:
        force_scaling = VarianceScaling(conversions_in.en_conversion_func(dataset.forces)/conversions_in.dist_conversion_func(1))
    # print('conversions in', conversions_in.en_conversion_func)
    # print('conversions out', conversions_out.en_conversion_func)

    if args.density_from_df or args.density_from_free_atoms:
        repr_model = nn.Identity()

        if args.density_from_df:
            dens_model = DFDensityCoeffs(
                orbital_basis=dataset.orbital_basis_num,
                radial_coeffs=dataset.radial_coeffs,
                dtype=args.dtype,
            )
        else:
            dens_model = FreeAtomDensityCoeffs(
                orbital_basis=dataset.orbital_basis_num,
                radial_coeffs=dataset.radial_coeffs,
                atom_dens=dataset.atom_dens,
                dtype=args.dtype,
            )
        if args.density_weight + args.dipole_moment_weight > 0:
            density_expansion = DensityExpansion
            expansion_model = density_expansion(dataset.orbital_basis_num,
                                                expansion_constraint=args.expansion_constraint,
                                                integral_constraint=args.integral_constraint,
                                                verbose=args.verbose,
                                                timing=args.timing,
                                                memory=args.memory,
                                                grid_scaling_factor=args.grid_scaling_factor,
                                                density_grad=args.density_grad,
                                                )
    # core density expansion not applicable here
    else:
        repr_class = EquivariantSphericalHarmonics

        repr_model = repr_class(
            orbital_basis=dataset.orbital_basis_num,
            order=args.order,
            num_features=args.num_features,
            num_basis_functions=args.num_basis_functions,
            num_modules=args.num_modules,
            num_residual_pre_x=args.num_residual_pre_x,
            num_residual_post_x=args.num_residual_post_x,
            num_residual_pre_vi=args.num_residual_pre_vi,
            num_residual_pre_vj=args.num_residual_pre_vj,
            num_residual_post_v=args.num_residual_post_v,
            num_residual_output=args.num_residual_output,
            num_radial_components=args.num_radial_components,
            num_neighbours=args.num_neighbours,
            basis_functions=args.basis_functions,
            cutoff=args.cutoff,
            activation=args.activation,
            clebsch_gordan=clebsch_gordan,
            verbose=args.verbose,
            timing=args.timing,
            memory=args.memory,
            normalize=args.normalize,
            parity=args.parity_dens,
            nonmixing_interaction=args.nonmixing_interaction,
            nonmixing_interaction_residual=args.nonmixing_interaction_residual,
        )

        density_coeffs_network = DensityCoeffsNetwork
        density_expansion = DensityExpansion

        # dens_model (DensityCoeffsNetwork) produces spherical_coeffs needed for either
        # DensityExpansion (grid) or DipoleMomentIntorCalc (analytic dipole). Create it when:
        # - density_coeffs (standard arch) OR
        # - dpm_intor + dipole needed (analytic path requires spherical_coeffs from density branch)
        need_spherical_coeffs = (
            args.density_weight > 0
            or (args.dipole_moment_weight > 0 and args.dpm_intor)
        )
        if args.density_coeffs or need_spherical_coeffs:
            dens_model = density_coeffs_network(
                orbital_basis=dataset.orbital_basis_num,
                order=args.order[-1],
                num_features=args.num_features,
                positive_coeffs=args.positive_coeffs,
                integral_constraint=args.integral_constraint,
                clebsch_gordan=clebsch_gordan,
                verbose=args.verbose,
                timing=args.timing,
                memory=args.memory,
                init_coeffs=dataset.L0_coeffs,
                coeff_weights=dataset.coeff_weights,
                pred_radial_coeffs=args.pred_radial_coeffs,
                init_radial_coeffs=dataset.radial_coeffs,
                ml_width_min=args.ml_width_min,
                ml_width_max=args.ml_width_max,
                scale_sph_order=args.scale_sph_order,
                normalize=args.normalize,
                parity=args.parity_dens,
                remove_atom_density=args.remove_atom_density,
                nonmixing=args.nonmixing_interaction,
                nonmixing_bias=args.nonmixing_interaction_residual,
                linear_out=args.remove_atom_density,
            )

        if args.density_weight > 0 or (args.dipole_moment_weight > 0 and not args.dpm_intor):
            expansion_model = density_expansion(dataset.orbital_basis_num,
                                                expansion_constraint=args.expansion_constraint,
                                                integral_constraint=args.integral_constraint,
                                                verbose=args.verbose,
                                                timing=args.timing,
                                                memory=args.memory,
                                                grid_scaling_factor=args.grid_scaling_factor,
                                                density_grad=args.density_grad,
                                                )
            if args.core_density_basis > 0:
                core_coeffs_model = density_coeffs_network(
                    orbital_basis=dataset.orbital_basis_num,
                    order=args.order[-1],
                    num_features=args.num_features,
                    positive_coeffs=args.positive_coeffs,
                    clebsch_gordan=clebsch_gordan,
                    verbose=args.verbose,
                    timing=args.timing,
                    memory=args.memory,
                    init_coeffs=dataset.L0_coeffs,
                    init_radial_coeffs=dataset.radial_coeffs,
                    ml_width_min=args.ml_width_min,
                    ml_width_max=args.ml_width_max,
                    coeff_weights=dataset.coeff_weights,
                    pred_radial_coeffs=args.pred_radial_coeffs,
                    scale_sph_order=args.scale_sph_order,
                    normalize=args.normalize,
                    parity=args.parity_dens,
                    core_basis_ratio=args.core_density_basis,
                    remove_atom_density=args.remove_atom_density,
                    linear_out=args.remove_atom_density,
                )
        else:
            expansion_model = None

    calculate_forces = args.forces_weight > 0

    if args.num_energy_features is None:
        args.num_energy_features = args.num_features
    if args.num_en_basis_functions is None:
        args.num_en_basis_functions = args.num_basis_functions
    if args.num_en_modules is None:
        args.num_en_modules = args.num_modules

    if args.energy_weight + args.forces_weight > 0:
        if args.remove_atom_density and args.append_atom_density:
            atom_dens = dataset.atom_dens
        else:
            atom_dens = None
        if args.energy_model == 'spherical':
            en_class = SphericalHarmonicsEnergyNetwork
            en_model = en_class(
                orbital_basis=dataset.orbital_basis_num,
                order=args.order_en,
                mixing_order=args.mixing_order_en,
                num_features=args.num_energy_features,
                num_basis_functions=args.num_en_basis_functions,
                num_modules=args.num_en_modules,
                num_residual_pre_x=args.num_residual_pre_x,
                num_residual_post_x=args.num_residual_post_x,
                num_residual_pre_vi=args.num_residual_pre_vi,
                num_residual_pre_vj=args.num_residual_pre_vj,
                num_residual_post_v=args.num_residual_post_v,
                num_residual_output=args.num_residual_output,
                num_radial_components=args.num_radial_components,
                num_neighbours=args.num_neighbours,
                basis_functions=args.basis_functions,
                cutoff=args.cutoff,
                activation=args.activation,
                clebsch_gordan=clebsch_gordan,
                calculate_forces=calculate_forces,
                verbose=args.verbose,
                timing=args.timing,
                normalize=args.normalize_en,
                parity=args.parity_en,
                atom_dens=atom_dens,
                L0_start=args.L0_start,
                size_extensive_norm=args.en_size_extensive_norm,
            )
        elif args.energy_model == 'spherical_embedding':
            en_class = SphericalHarmonicsEmbeddingEnergyNetwork
            en_model = en_class(
                orbital_basis=dataset.orbital_basis_num,
                order=args.order_en,
                mixing_order=args.mixing_order_en,
                num_features=args.num_energy_features,
                num_basis_functions=args.num_en_basis_functions,
                num_modules=args.num_en_modules,
                num_residual_pre_x=args.num_residual_pre_x,
                num_residual_post_x=args.num_residual_post_x,
                num_residual_pre_vi=args.num_residual_pre_vi,
                num_residual_pre_vj=args.num_residual_pre_vj,
                num_residual_post_v=args.num_residual_post_v,
                num_residual_output=args.num_residual_output,
                num_radial_components=args.num_radial_components,
                num_neighbours=args.num_neighbours,
                basis_functions=args.basis_functions,
                cutoff=args.cutoff,
                activation=args.activation,
                clebsch_gordan=clebsch_gordan,
                calculate_forces=calculate_forces,
                verbose=args.verbose,
                timing=args.timing,
                normalize=args.normalize_en,
                parity=args.parity_en,
                atom_dens=atom_dens,
            )
        elif args.energy_model == 'spherical_linear':
            en_model = SphericalLinearEnergyNetwork(
                orbital_basis=dataset.orbital_basis_num,
                order=args.order_en,
                num_features=args.num_energy_features,
                # how many modules are stacked for calculating atomic features (iterations)
                num_modules=args.num_en_modules,
                activation=args.activation,
                clebsch_gordan=clebsch_gordan,
                calculate_forces=calculate_forces,
                compressed_extraction=args.compressed_extraction,
                verbose=args.verbose,
                timing=args.timing,
                pred_radial_coeffs=args.pred_radial_coeffs,
                normalize=args.normalize_en,
                parity=args.parity_en,
            )
        elif args.energy_model == 'representation':
            en_model = RepresentationEnergyNetwork(
                order=args.order_en,
                num_features=args.num_energy_features,
                activation=args.activation,
                clebsch_gordan=clebsch_gordan,
                calculate_forces=calculate_forces,
                verbose=args.verbose,
                timing=args.timing,
                parity=args.parity_en,
            )
        else:
            args.energy_model = None

    if args.energy_min_weight > 0:
        functional = LDAFunctional(z_vals, verbose=args.verbose,
                                   energy_offset=args.energy_offset,
                                   store_energy=(args.energy_model is None))
        functional_en_model = nn.Sequential(expansion_model, functional)

    # Use dens_model (produces spherical_coeffs) when needed for density or analytic dipole
    if args.density_coeffs or (args.dipole_moment_weight > 0 and args.dpm_intor):
        density_model = nn.Sequential(repr_model, dens_model)
    else:
        density_model = repr_model

    property_models = {}
    calculate_forces_dict = {}
    if args.density_weight > 0 or (args.dipole_moment_weight > 0 and not args.dpm_intor):
        if args.core_density_basis > 0:
            property_models['core_density'] = core_coeffs_model
            calculate_forces_dict['core_density'] = False
        property_models['density'] = expansion_model
        calculate_forces_dict['density'] = False
    if args.energy_min_weight > 0:
        property_models['energy_min'] = functional_en_model
        calculate_forces_dict['energy_min'] = False
    if args.energy_weight + args.forces_weight > 0 and args.energy_model is not None:
        property_models['energy'] = en_model
        calculate_forces_dict['energy'] = calculate_forces
    if args.dipole_moment_weight:
        if args.dpm_intor:
            property_models['dipole_moment'] = DipoleMomentIntorCalc(
                orbital_basis=dataset.orbital_basis_num,
                remove_atom_density=args.remove_atom_density,
                dipole_every_n_steps=getattr(args, 'dipole_every_n_steps', 1),
            )
        else:
            property_models['dipole_moment'] = DipoleMomentCalc()
        calculate_forces_dict['dipole_moment'] = False
    # print('property models', property_models)

    model = DFTNetwork(density_model, property_models,
                       calculate_forces_dict=calculate_forces_dict,
                       verbose=args.verbose,
                       memory=args.memory,
                       conversions_in=conversions_in,
                       conversions_out=conversions_out,
                       scaling=force_scaling,
                       remove_atom_density=args.remove_atom_density,
                       )
    # print('dft network', model)
    if args.restart is not None:
        directory = args.restart  # load directory name
    # load latest checkpoint
        checkpoint_path = os.path.join(directory, 'checkpoints')  # checkpoint directory
        latest_path = os.path.join(checkpoint_path, 'latest_checkpoint.pth')
        if os.path.isfile(latest_path):
            checkpoint = torch.load(
                latest_path,
                map_location='cpu',
                weights_only=False,
            )
            model_code = checkpoint['ID']
        else:
            # Recovered paper models often have only best_<id>.pth at the run root.
            root_bests = sorted(glob.glob(os.path.join(directory, 'best_*.pth')))
            if not root_bests:
                root_bests = sorted(glob.glob(os.path.join(checkpoint_path, 'best_*.pth')))
            if not root_bests:
                raise FileNotFoundError(
                    f"No latest_checkpoint.pth or best_*.pth under {directory}"
                )
            model_code = os.path.basename(root_bests[0])[len('best_'):-len('.pth')]
            checkpoint = {'ID': model_code}
        best_model_path = 'best_' + model_code + '.pth'
        if train:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict_path = os.path.join(args.restart, best_model_path)
            if not os.path.isfile(state_dict_path):
                # Fallback: trainer may have saved only phase-named checkpoints
                # (best_checkpoint_energy.pth / best_checkpoint_density.pth)
                need_energy = args.energy_weight + args.forces_weight > 0
                fallback_candidates = (
                    [os.path.join(checkpoint_path, 'best_checkpoint_energy.pth')]
                    if need_energy
                    else []
                ) + [
                    os.path.join(checkpoint_path, 'best_checkpoint_density.pth'),
                    os.path.join(checkpoint_path, 'latest_checkpoint.pth'),
                ]
                loaded = None
                for candidate in fallback_candidates:
                    if os.path.isfile(candidate):
                        loaded = torch.load(
                            candidate, map_location='cpu', weights_only=False
                        )
                        state_dict = loaded.get('model_state_dict', loaded)
                        state_dict_path = candidate
                        break
                if loaded is None:
                    raise FileNotFoundError(
                        f"Best checkpoint not found: {state_dict_path} and no fallback "
                        f"(best_checkpoint_energy.pth / best_checkpoint_density.pth) in {checkpoint_path}"
                    )
            else:
                state_dict = torch.load(
                    state_dict_path, map_location='cpu', weights_only=False
                )
                if isinstance(state_dict, dict) and 'model_state_dict' in state_dict:
                    state_dict = state_dict['model_state_dict']
            # Check for MD: energy/forces require a full model, not density-only
            if args.energy_weight + args.forces_weight > 0:
                has_energy = any('property_models.energy' in k for k in state_dict.keys())
                if not has_energy:
                    raise RuntimeError(
                        f"Checkpoint {state_dict_path} is density-only (no energy model). "
                        "MD requires a model trained with energy+forces. "
                        "Use a checkpoint from joint density+energy training, or see "
                        "paper/models/polythiophene/archive_old_models/ (may need legacy code)."
                    )
        # print('state_dict_path', state_dict_path)
        if not train and args.load_from is not None and args.density_weight > 0:
            # print('loading from', args.load_from)
            load_code = args.load_from.split('_')[-1]
            model_dict = torch.load(
                os.path.join(args.load_from, 'best_' + load_code + '.pth'),
                map_location='cpu',
                weights_only=False,
            )
            for key in model_dict.keys():
                if 'property_models.density' in key:
                    state_dict[key] = model_dict[key]
        _drop_placeholder_scaling_std(state_dict)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        if 'scaling.std' in missing:
            if _scaling_std_recoverable(args, dataset):
                _recover_scaling_std(model, force_scaling)
            missing = [key for key in missing if key != 'scaling.std']
        if len(unexpected) > 0:
            for key in unexpected:
                if _is_fatal_unexpected_key(key, args):
                    print('Unexpected keywords', key)
                    if args.density_weight + args.df_weight > 0:
                        raise Exception('Unexpected keywords in density model state dict')
                    raise Exception('Unexpected keywords in energy model state dict')
                if 'integral_constraint' in key and args.verbose:
                    print(
                        f'Ignoring trained {key}: model was built with '
                        "args.integral_constraint unset, so the checkpoint's "
                        'fine-tuned integral scale is dropped rather than applied.'
                    )
        if len(missing) > 0 and not args.ignore_missing_keywords:
            print('missing', missing)
            for key in missing:
                if not _is_fatal_missing_key(key, args):
                    continue
                print('Missing keywords', key)
                if args.df_weight > 0 and 'property_models.density' not in key:
                    raise Exception('Missing keywords in df model state dict')
                raise Exception('Missing keywords in density coeffs model state dict')
    if not train:
        # print('dtype type', type(args.dtype))
        model.to(args.dtype)
        if use_gpu:
            print('using GPU')
            model.cuda()
        # if there are multiple GPUs, wrap the model in DataParallel
        # "module" is used whenever direct access is needed, e.g. for parameters,
        # whereas "model" may be DataParallel and is used for inference only

        if use_gpu and args.multiple_gpus and torch.cuda.device_count() > 1:
            model = torch.nn.DataParallel(model)

    if args.compile:
        model.enable_compile(compile_density=args.compile_density)

    # print('train', train)
    # print('density model end of load_model:', model.density_repr_model[1].spherical_output.linear[0].weight[:5, :5])
    # print('density model end of load_model:', model.density_repr_model[1].linear_output.linear[0].weight[:5, :5])
    
    return model
