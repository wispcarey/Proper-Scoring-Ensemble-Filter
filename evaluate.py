import os

# Force a non-GUI backend in headless runs (must be set before matplotlib imports).
os.environ.setdefault("MPLBACKEND", "Agg")

import torch
import torch.nn as nn
import time

from config.cli import get_parameters

from psef.utils.legacy import setup_optimizer_and_scheduler, load_checkpoint
from psef.utils.legacy import build_observation_operator, get_dataloader, redirect_output, should_redirect_output

from psef.training.legacy import (
    get_test_initialization_config,
    get_test_initialization_tag,
    print_test_results,
    set_models,
    test_model,
)


if __name__ == "__main__":
    args = get_parameters()
    
    if args.cp_load_path == "no":
        # raise ValueError("The parameter cp_load_path is invalid.")
        folder_name = os.path.join("save", f"benchmark_{args.dataset}_{args.sigma_y}_{args.v}_{args.device}")
    else:
        folder_name = os.path.dirname(args.cp_load_path)
        if folder_name == "":
            folder_name = "."

    os.makedirs(folder_name, exist_ok=True)
    if args.suffix.endswith('_tuned'):
        save_suffix = args.suffix[:-6]
    else:
        save_suffix = args.suffix
    init_tag = get_test_initialization_tag(args)
    if init_tag:
        save_suffix += f"_{init_tag}"
    
    # redirect output
    with redirect_output(save_output=should_redirect_output(args), save_folder=folder_name, filename="test_output.txt"):
        if args.seed is not None and args.seed != "None":
            torch.manual_seed(int(args.seed))

        # H_info
        H_info = build_observation_operator(args)

        # modify test_batch_size
        # Only high-dimensional systems need this CPU memory safeguard.  Keeping
        # the requested L63 batch size is required so every method sees the same
        # trajectory-to-observation-noise mapping (and the same PF cache shape).
        if (
            args.N in [60, 100]
            and args.device == 'cpu'
            and args.dataset in {'lorenz96', 'ks'}
        ):
            args.test_batch_size = args.test_batch_size // 2
        test_loader = get_dataloader(args, test_only=True)
        
        # print test information
        print(f"Test on {args.test_traj_num} trajectories with the length {args.test_steps} and ensemble size {args.N}. Observation noise sigma_y={args.sigma_y}.")

        # set model
        model_list = set_models(args)
        model, infl_model, local_model, st_model1, st_model2 = model_list

        # optimizer
        optimizer, scheduler = setup_optimizer_and_scheduler(model_list, args)

        # load checkpoint
        if args.cp_load_path != "no":
            load_checkpoint(model_list, None, None, filename=args.cp_load_path, use_data_parallel=args.use_data_parallel)

        # test
        print("Test NN Results")
        t_start = time.time()
        test_results = test_model(
            test_loader,
            model_list,
            args,
            H_info=H_info,
            plot_figures=args.save_test_figures,
            fig_name=f'{folder_name}/test_{args.N}_0{save_suffix}',
            save_pdf=False,
        )
        test_results['evaluation_device'] = str(next(model.parameters()).device)
        print_test_results(test_results)
        t_inference = time.time() - t_start
        print(f"Inference finished with time {t_inference: .2f}s.")
        
        # loc_tensor= test_results['loc_tensor']
        # if args.no_localization:
        #     loc_mean = loc_tensor
        #     loc_std = loc_tensor
        # else:
        #     loc_mean = torch.mean(loc_tensor, dim=(0,1)) 
        #     loc_std = torch.std(loc_tensor, dim=(0,1)) 
        
        # save results
        tensor_dict = {
            'nn': {
                'mean_rmse': test_results.get('mean_rmse', float('nan')),
                'std_rmse': test_results.get('std_rmse', float('nan')),
                'mean_rrmse': test_results.get('mean_rrmse', float('nan')),
                'std_rrmse': test_results.get('std_rrmse', float('nan')), 
                'rank_freq_var': test_results.get('rank_freq_var', float('nan')),
                'rank_total_samples': test_results.get('rank_total_samples', 0),
                'rank_num_state_dims': test_results.get('rank_num_state_dims', 0),
                'rank_freq_var_by_dim': test_results.get('rank_freq_var_by_dim', []),
                'rank_freq_var_by_traj': test_results.get('rank_freq_var_by_traj', []),
                'rank_total_samples_by_traj': test_results.get('rank_total_samples_by_traj', []),
                'rank_freq_var_times_samples_by_traj': test_results.get(
                    'rank_freq_var_times_samples_by_traj', []
                ),
                'rank_valid_traj_count': test_results.get('rank_valid_traj_count', 0),
                'mean_rank_freq_var_times_samples': test_results.get(
                    'mean_rank_freq_var_times_samples', float('nan')
                ),
                'std_rank_freq_var_times_samples': test_results.get(
                    'std_rank_freq_var_times_samples', float('nan')
                ),
                'mean_es1': test_results.get('mean_es1', float('nan')),
                'std_es1': test_results.get('std_es1', float('nan')),
                'mean_vs': test_results.get('mean_vs', float('nan')),
                'std_vs': test_results.get('std_vs', float('nan')),
                'mean_res1': test_results.get('mean_res1', float('nan')),
                'std_res1': test_results.get('std_res1', float('nan')),
                'mean_pf_crps': test_results.get('mean_pf_crps', float('nan')),
                'std_pf_crps': test_results.get('std_pf_crps', float('nan')),
                'mean_pf_crps_state_avg': test_results.get('mean_pf_crps_state_avg', float('nan')),
                'std_pf_crps_state_avg': test_results.get('std_pf_crps_state_avg', float('nan')),
                'mean_pf_crps_pca_avg': test_results.get('mean_pf_crps_pca_avg', float('nan')),
                'std_pf_crps_pca_avg': test_results.get('std_pf_crps_pca_avg', float('nan')),
                'mean_pf_crps_state_dim1': test_results.get('mean_pf_crps_state_dim1', float('nan')),
                'std_pf_crps_state_dim1': test_results.get('std_pf_crps_state_dim1', float('nan')),
                'mean_pf_crps_state_dim2': test_results.get('mean_pf_crps_state_dim2', float('nan')),
                'std_pf_crps_state_dim2': test_results.get('std_pf_crps_state_dim2', float('nan')),
                'mean_pf_crps_state_dim3': test_results.get('mean_pf_crps_state_dim3', float('nan')),
                'std_pf_crps_state_dim3': test_results.get('std_pf_crps_state_dim3', float('nan')),
                'mean_pf_crps_pca_dim1': test_results.get('mean_pf_crps_pca_dim1', float('nan')),
                'std_pf_crps_pca_dim1': test_results.get('std_pf_crps_pca_dim1', float('nan')),
                'mean_pf_crps_pca_dim2': test_results.get('mean_pf_crps_pca_dim2', float('nan')),
                'std_pf_crps_pca_dim2': test_results.get('std_pf_crps_pca_dim2', float('nan')),
                'mean_pf_crps_pca_dim3': test_results.get('mean_pf_crps_pca_dim3', float('nan')),
                'std_pf_crps_pca_dim3': test_results.get('std_pf_crps_pca_dim3', float('nan')),
                'mean_pf_rcrps': test_results.get('mean_pf_rcrps', float('nan')),
                'std_pf_rcrps': test_results.get('std_pf_rcrps', float('nan')),
                'valid_percent': test_results.get('no_nan_percent', 0.0),
                'pf_cov_diff': test_results.get('mean_pf_cov_diff', float('nan')),
                'pf_rcov_diff': test_results.get('mean_pf_rcov_diff', float('nan')),
                'pf_rmse': test_results.get('mean_pf_rmse', float('nan')),
                'pf_rrmse': test_results.get('mean_pf_rrmse', float('nan')),
                'mean_pf_energy_distance': test_results.get('mean_pf_energy_distance', float('nan')),
                'std_pf_energy_distance': test_results.get('std_pf_energy_distance', float('nan')),
                'se_pf_energy_distance': test_results.get('se_pf_energy_distance', float('nan')),
                'mean_pf_energy_distance_traj': test_results.get('mean_pf_energy_distance_traj', float('nan')),
                'std_pf_energy_distance_traj': test_results.get('std_pf_energy_distance_traj', float('nan')),
                'pf_energy_distance_valid_trajectories': test_results.get(
                    'pf_energy_distance_valid_trajectories', 0
                ),
                'mean_pf_energy_distance_by_group': test_results.get('mean_pf_energy_distance_by_group', None),
                'std_pf_energy_distance_by_group': test_results.get('std_pf_energy_distance_by_group', None),
                'se_pf_energy_distance_by_group': test_results.get('se_pf_energy_distance_by_group', None),
                'pf_energy_distance_valid_trajectories_by_group': test_results.get('pf_energy_distance_valid_trajectories_by_group', None),
                'pf_energy_distance_subsample_groups': test_results.get('pf_energy_distance_subsample_groups', None),
                'pf_energy_distance_num_groups': test_results.get('pf_energy_distance_num_groups', 0),
                'pf_energy_distance_subsample_group': test_results.get('pf_energy_distance_subsample_group', None),
                'loc_diff_dist': getattr(args, 'diff_dist', None),
                'mean_assim_time_w':test_results.get('assim_step_time_mean_weighted', float('nan')),
                'std_assim_time_w':test_results.get('assim_step_time_std_weighted', float('nan')),
                'mean_assim_time':test_results.get('assim_step_time_mean', float('nan')),
                'std_assim_time':test_results.get('assim_step_time_std', float('nan')),
            },
            'cp_load_path': getattr(args, 'cp_load_path', None),
            'sigma_y': getattr(args, 'sigma_y', None),
            'test_initialization': get_test_initialization_config(args),
            'time': t_inference,
            'test_results': test_results,
        }
        
        # print(torch.mean((ens_tensor_enkf.mean(dim=2) - ens_tensor_nn.mean(dim=2))**2, dim=(1,2))[:100])
        
        torch.save(tensor_dict, os.path.join(folder_name, f"output_records_{args.N}{save_suffix}.pt"))
