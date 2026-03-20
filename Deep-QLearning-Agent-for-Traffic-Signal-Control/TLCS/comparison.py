import matplotlib.pyplot as plt
import numpy as np
import os

def load_data(filepath):
    """Load data from text file"""
    with open(filepath, 'r') as f:
        return [float(line.strip()) for line in f]

# Load all data
print("Loading data...")
rl_queue = load_data('models/model_16/test/plot_queue_data.txt')
fixed_queue = load_data('comparison/fixed_time_baseline_2000_rev/plot_queue_data.txt')

rl_waiting = load_data('models/model_16/test/plot_avg_waiting_time_data.txt')
fixed_waiting = load_data('comparison/fixed_time_baseline_2000_rev/plot_avg_waiting_time_data.txt')

rl_reward = load_data('models/model_16/test/plot_reward_data.txt')
fixed_reward = load_data('comparison/fixed_time_baseline_2000_rev/plot_reward_data.txt')

# Calculate statistics
print("\nCalculating statistics...")
metrics = {
    'Queue Length': {
        'rl_avg': np.mean(rl_queue),
        'fixed_avg': np.mean(fixed_queue),
        'rl_max': np.max(rl_queue),
        'fixed_max': np.max(fixed_queue),
        'rl_data': rl_queue,
        'fixed_data': fixed_queue,
        'unit': 'vehicles',
        'lower_is_better': True
    },
    'Avg Waiting Time': {
        'rl_avg': np.mean(rl_waiting),
        'fixed_avg': np.mean(fixed_waiting),
        'rl_max': np.max(rl_waiting),
        'fixed_max': np.max(fixed_waiting),
        'rl_data': rl_waiting,
        'fixed_data': fixed_waiting,
        'unit': 'seconds',
        'lower_is_better': True
    },
    'Cumulative Reward': {
        'rl_total': np.sum(rl_reward),
        'fixed_total': np.sum(fixed_reward),
        'rl_avg': np.mean(rl_reward),
        'fixed_avg': np.mean(fixed_reward),
        'rl_data': rl_reward,
        'fixed_data': fixed_reward,
        'unit': '',
        'lower_is_better': False
    }
}

# Calculate improvements
for metric_name, data in metrics.items():
    if metric_name == 'Cumulative Reward':
        if data['fixed_total'] != 0:
            data['improvement'] = ((data['rl_total'] - data['fixed_total']) / abs(data['fixed_total'])) * 100
        else:
            data['improvement'] = 0
    else:
        if data['fixed_avg'] != 0:
            data['improvement'] = ((data['fixed_avg'] - data['rl_avg']) / data['fixed_avg']) * 100
        else:
            data['improvement'] = 0

# Print statistics
print("\n" + "="*70)
print("PERFORMANCE COMPARISON: RL Agent vs Fixed-Time Control")
print("="*70)

for metric_name, data in metrics.items():
    print(f"\n{metric_name}:")
    if metric_name == 'Cumulative Reward':
        print(f"  RL Agent Total:     {data['rl_total']:,.0f} {data['unit']}")
        print(f"  Fixed-Time Total:   {data['fixed_total']:,.0f} {data['unit']}")
        print(f"  RL Agent Avg:       {data['rl_avg']:,.2f} {data['unit']}")
        print(f"  Fixed-Time Avg:     {data['fixed_avg']:,.2f} {data['unit']}")
    else:
        print(f"  RL Agent Avg:       {data['rl_avg']:.2f} {data['unit']}")
        print(f"  Fixed-Time Avg:     {data['fixed_avg']:.2f} {data['unit']}")
        print(f"  RL Agent Max:       {data['rl_max']:.2f} {data['unit']}")
        print(f"  Fixed-Time Max:     {data['fixed_max']:.2f} {data['unit']}")
    
    if data['improvement'] > 0:
        if data['lower_is_better']:
            print(f"  Improvement:        ↓ {data['improvement']:.2f}% (better)")
        else:
            print(f"  Improvement:        ↑ {data['improvement']:.2f}% (better)")
    else:
        if data['lower_is_better']:
            print(f"  Improvement:        ↑ {abs(data['improvement']):.2f}% (worse)")
        else:
            print(f"  Improvement:        ↓ {abs(data['improvement']):.2f}% (worse)")

print("\n" + "="*70)

# Create comprehensive visualization
fig = plt.figure(figsize=(18, 12))
gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)

metric_list = ['Queue Length', 'Avg Waiting Time', 'Cumulative Reward']
colors = {'rl': '#2ecc71', 'fixed': '#e74c3c'}

for idx, metric_name in enumerate(metric_list):
    data = metrics[metric_name]
    
    # Left column: Time series plots
    ax1 = fig.add_subplot(gs[idx, 0])
    ax1.plot(data['rl_data'], label='RL Agent', linewidth=1.5, alpha=0.8, color=colors['rl'])
    ax1.plot(data['fixed_data'], label='Fixed-Time', linewidth=1.5, alpha=0.7, color=colors['fixed'])
    ax1.set_xlabel('Simulation Step', fontsize=10)
    
    if metric_name == 'Cumulative Reward':
        ax1.set_ylabel(f'{metric_name}', fontsize=10)
        ax1.set_title(f'{metric_name} Over Time', fontsize=11, fontweight='bold')
    else:
        ax1.set_ylabel(f'{metric_name} ({data["unit"]})', fontsize=10)
        ax1.set_title(f'{metric_name} Over Time', fontsize=11, fontweight='bold')
    
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # Right column: Bar comparisons
    ax2 = fig.add_subplot(gs[idx, 1])
    
    if metric_name == 'Cumulative Reward':
        values = [data['rl_total'], data['fixed_total']]
        ylabel = f'Total {metric_name}'
    else:
        values = [data['rl_avg'], data['fixed_avg']]
        ylabel = f'Average {metric_name} ({data["unit"]})'
    
    bars = ax2.bar(['RL Agent', 'Fixed-Time'], values,
                   color=[colors['rl'], colors['fixed']], 
                   alpha=0.7, edgecolor='black', linewidth=1.5)
    
    ax2.set_ylabel(ylabel, fontsize=10)
    ax2.set_title(f'{metric_name} Comparison', fontsize=11, fontweight='bold')
    ax2.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar in bars:
        height = bar.get_height()
        if metric_name == 'Cumulative Reward':
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:,.0f}',
                    ha='center', va='bottom', fontsize=10, fontweight='bold')
        else:
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}',
                    ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # Add improvement annotation
    improvement = data['improvement']
    max_val = max(values)
    min_val = min(values)
    
    if improvement > 0:
        if data['lower_is_better']:
            color = 'green'
            bgcolor = 'lightgreen'
            text = f'Reduced by\n{improvement:.1f}%'
        else:
            color = 'green'
            bgcolor = 'lightgreen'
            text = f'Improved by\n{improvement:.1f}%'
    else:
        if data['lower_is_better']:
            color = 'red'
            bgcolor = 'lightcoral'
            text = f'Increased by\n{abs(improvement):.1f}%'
        else:
            color = 'red'
            bgcolor = 'lightcoral'
            text = f'Decreased by\n{abs(improvement):.1f}%'
    
    ax2.annotate(text,
                xy=(0.5, max_val * 0.5),
                xytext=(0.5, max_val * 0.7),
                ha='center', fontsize=10, fontweight='bold', color=color,
                bbox=dict(boxstyle='round,pad=0.5', facecolor=bgcolor, alpha=0.7),
                arrowprops=dict(arrowstyle='->', color=color, lw=2))

# Add overall title
fig.suptitle('Comprehensive Performance Comparison: RL Agent vs Fixed-Time Control', 
             fontsize=14, fontweight='bold', y=0.995)

# Save figure
os.makedirs('comparison', exist_ok=True)
output_path = 'comparison/comprehensive_rl_vs_fixed_comparison.png'
plt.savefig(output_path, dpi=300, bbox_inches='tight')
print(f"\nVisualization saved: {output_path}")
plt.close()

print("\nComparison complete!")