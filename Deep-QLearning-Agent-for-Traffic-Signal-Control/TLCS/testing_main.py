from __future__ import absolute_import
from __future__ import print_function

import os
from shutil import copyfile
import numpy as np

from testing_simulation import Simulation
from generator import TrafficGenerator
from model import TestModel
from visualization import Visualization
from utils import import_test_configuration, set_sumo, set_test_path


if __name__ == "__main__":

    config = import_test_configuration(config_file='testing_settings.ini')
    sumo_cmd = set_sumo(config['gui'], config['sumocfg_file_name'], config['max_steps'])
    model_path, plot_path = set_test_path(config['models_path_name'], config['model_to_test'])

    Model = TestModel(
        input_dim=config['num_states'],
        model_path=model_path
    )

    TrafficGen = TrafficGenerator(
        config['max_steps'], 
        config['n_cars_generated']
    )

    Visualization = Visualization(
        plot_path, 
        dpi=96
    )
        
    Simulation = Simulation(
        Model,
        TrafficGen,
        sumo_cmd,
        config['max_steps'],
        config['green_duration'],
        config['yellow_duration'],
        config['num_states'],
        config['num_actions']
    )

    print('\n----- Test episode')
    simulation_time = Simulation.run(config['episode_seed'])  # run the simulation
    print('Simulation time:', simulation_time, 's')

    print("----- Testing info saved at:", plot_path)

    copyfile(src='testing_settings.ini', dst=os.path.join(plot_path, 'testing_settings.ini'))

    # Save all plots and data
    Visualization.save_data_and_plot(
        data=Simulation.reward_episode, 
        filename='reward', 
        xlabel='Action step', 
        ylabel='Reward'
    )
    
    Visualization.save_data_and_plot(
        data=Simulation.queue_length_episode, 
        filename='queue', 
        xlabel='Step', 
        ylabel='Queue length (vehicles)'
    )
    
    Visualization.save_data_and_plot(
        data=Simulation.avg_waiting_time_episode, 
        filename='avg_waiting_time', 
        xlabel='Step', 
        ylabel='Average waiting time per vehicle (s)'
    )

    # Calculate and display statistics
    avg_queue = np.mean(Simulation.queue_length_episode)
    max_queue = np.max(Simulation.queue_length_episode)
    total_reward = np.sum(Simulation.reward_episode)
    avg_waiting_time = np.mean(Simulation.avg_waiting_time_episode)
    max_waiting_time = np.max(Simulation.avg_waiting_time_episode)
    
    print(f"\n----- Statistics:")
    print(f"Average Queue Length: {avg_queue:.2f} vehicles")
    print(f"Maximum Queue Length: {max_queue} vehicles")
    print(f"Total Cumulative Reward: {total_reward:.0f}")
    print(f"Average Waiting Time per Vehicle: {avg_waiting_time:.2f} seconds")
    print(f"Maximum Average Waiting Time: {max_waiting_time:.2f} seconds")
