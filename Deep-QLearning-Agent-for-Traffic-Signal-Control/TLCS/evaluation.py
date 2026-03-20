import numpy as np

# --------------------------------------------------
# Data Loading
# --------------------------------------------------

def load_data(filepath):
    """
    Load queue length data from a text file.
    Each line should contain a single float value.
    """
    with open(filepath, 'r') as f:
        return np.array([float(line.strip()) for line in f if line.strip()])


# --------------------------------------------------
# Metric Calculations
# --------------------------------------------------

def calculate_delay_metrics(queue_data, step_time=1.0):
    """
    Estimate delay metrics from queue length.
    Assumes each queue length persists for step_time seconds.
    """
    total_delay = np.sum(queue_data) * step_time
    avg_delay = total_delay / len(queue_data)
    return total_delay, avg_delay


def calculate_stability(queue_data, window=500):
    """
    Stability metric based on standard deviation
    during steady-state (last window steps).
    """
    tail = queue_data[-window:] if len(queue_data) >= window else queue_data
    return np.std(tail)


def congestion_ratio(queue_data, threshold=50):
    """
    Percentage of time the system remains congested.
    """
    return np.sum(queue_data > threshold) / len(queue_data) * 100


def calculate_metrics(queue_data, name="Model"):
    """
    Compute all evaluation metrics for a controller.
    """
    total_delay, avg_delay = calculate_delay_metrics(queue_data)

    metrics = {
        'name': name,
        'avg_queue': np.mean(queue_data),
        'median_queue': np.median(queue_data),
        'std_queue': np.std(queue_data),
        'min_queue': np.min(queue_data),
        'max_queue': np.max(queue_data),
        'total_delay': total_delay,
        'avg_delay': avg_delay,
        'steady_std': calculate_stability(queue_data),
        'congestion_ratio': congestion_ratio(queue_data)
    }

    return metrics


# --------------------------------------------------
# Printing & Reporting
# --------------------------------------------------

def print_metrics(metrics):
    """
    Print metrics in a formatted, viva-ready table.
    """
    print("\n" + "=" * 70)
    print(f"EVALUATION METRICS : {metrics['name']}")
    print("=" * 70)
    print(f"{'Metric':<35} {'Value'}")
    print("-" * 70)

    print(f"{'Average Queue Length':<35} {metrics['avg_queue']:.2f} vehicles")
    print(f"{'Median Queue Length':<35} {metrics['median_queue']:.2f} vehicles")
    print(f"{'Queue Std Deviation':<35} {metrics['std_queue']:.2f}")
    print(f"{'Minimum Queue Length':<35} {metrics['min_queue']:.2f} vehicles")
    print(f"{'Maximum Queue Length':<35} {metrics['max_queue']:.2f} vehicles")
    print(f"{'Average Delay':<35} {metrics['avg_delay']:.2f} veh-sec")
    print(f"{'Total Delay':<35} {metrics['total_delay']:.2f} veh-sec")
    print(f"{'Steady-State Std Dev':<35} {metrics['steady_std']:.2f}")
    print(f"{'Congestion Ratio (>50)':<35} {metrics['congestion_ratio']:.2f}%")

    print("=" * 70)


# --------------------------------------------------
# Model Comparison
# --------------------------------------------------

def compare_models(baseline, model):
    """
    Compare a controller against a baseline.
    """
    print("\n" + "=" * 70)
    print(f"MODEL COMPARISON : {model['name']} vs {baseline['name']}")
    print("=" * 70)

    def percent_change(base, new):
        return ((base - new) / base) * 100

    print(f"{baseline['name']} Avg Queue     : {baseline['avg_queue']:.2f}")
    print(f"{model['name']} Avg Queue       : {model['avg_queue']:.2f}")
    print(f"Queue Reduction             : "
          f"{percent_change(baseline['avg_queue'], model['avg_queue']):.2f}%")

    print(f"\nDelay Reduction             : "
          f"{percent_change(baseline['avg_delay'], model['avg_delay']):.2f}%")

    print(f"Stability Improvement       : "
          f"{baseline['steady_std'] - model['steady_std']:.2f}")

    print(f"Congestion Reduction        : "
          f"{baseline['congestion_ratio'] - model['congestion_ratio']:.2f}%")

    print("=" * 70)


# --------------------------------------------------
# Main Execution
# --------------------------------------------------

if __name__ == "__main__":

    print("\n" + "=" * 70)
    print("OFFLINE MODEL EVALUATION")
    print("=" * 70)

    # Load Fixed-Time Baseline
    fixed_queue = load_data(
        "comparison/fixed_time_baseline_2000/plot_queue_data.txt"
    )
    fixed_metrics = calculate_metrics(
        fixed_queue, "Fixed-Time Baseline"
    )
    print_metrics(fixed_metrics)

    # Load RL Agent (DQN)
    rl_queue = load_data(
        "models/model_15/test/plot_queue_data.txt"
    )
    rl_metrics = calculate_metrics(
        rl_queue, "RL Agent (DQN)"
    )
    print_metrics(rl_metrics)

    # Compare Controllers
    compare_models(fixed_metrics, rl_metrics)

    print("\n✓ Evaluation completed successfully.\n")
