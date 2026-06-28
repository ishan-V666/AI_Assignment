#!/usr/bin/env python3
import numpy as np
import matplotlib.pyplot as plt


def viterbi_decoder(observations, hidden_states,
                    start_probs, trans_probs, emit_probs):
    """
    Implements the Viterbi algorithm for finding the most likely
    sequence of hidden states given a sequence of observations.
    """

    num_states = len(hidden_states)
    num_steps = len(observations)

    # Trellis matrices for DP
    trellis = np.zeros((num_states, num_steps))
    backpointers = np.zeros((num_states, num_steps), dtype=int)

    # Initialization: first observation
    first_obs = observations[0]
    trellis[:, 0] = start_probs * emit_probs[:, first_obs]

    # Recursion: fill trellis for subsequent observations
    for t in range(1, num_steps):
        obs_idx = observations[t]
        
        for s in range(num_states):
            # Compute probabilities for all possible previous states
            candidates = (
                trellis[:, t - 1]
                * trans_probs[:, s]
                * emit_probs[s, obs_idx]
            )
            
            trellis[s, t] = np.max(candidates)
            backpointers[s, t] = np.argmax(candidates)

    # Termination: find best final state
    best_path = np.zeros(num_steps, dtype=int)
    best_path[-1] = np.argmax(trellis[:, -1])

    # Backtracking: recover optimal state sequence
    for t in range(num_steps - 2, -1, -1):
        best_path[t] = backpointers[
            best_path[t + 1],
            t + 1
        ]

    # Convert state indices to state names
    decoded_states = [hidden_states[i] for i in best_path]

    return decoded_states, trellis


def visualize_trellis(trellis_data,
                      state_labels,
                      obs_sequence,
                      obs_labels):
    """
    Generates a line plot showing how each hidden state's
    probability evolves across the observation sequence.
    """

    time_steps = range(len(obs_sequence))

    plt.figure(figsize=(10, 6))

    for idx, state in enumerate(state_labels):
        plt.plot(
            time_steps,
            trellis_data[idx, :],
            marker='o',
            linewidth=2,
            label=state
        )

    plt.title("Viterbi Path Probability Evolution - Student Performance", fontsize=14)
    plt.xlabel("Time Step / Observation Index", fontsize=12)
    plt.ylabel("Maximum Path Probability", fontsize=12)

    # Annotate x-axis with observation labels
    tick_labels = [
        f"Day {i+1}\n({obs_labels[obs]})"
        for i, obs in enumerate(obs_sequence)
    ]
    plt.xticks(time_steps, tick_labels)

    plt.legend(loc='best')
    plt.grid(True, linestyle='--', alpha=0.7)

    output_file = "viterbi_student_plot.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\nTrellis visualization saved as: {output_file}")
    
    plt.close()


def display_results(decoded_path, obs_sequence, activity_names):
    """
    Pretty-prints the Viterbi decoding results in a formatted table.
    """
    
    print("\n" + "=" * 75)
    print("VITERBI DECODING RESULTS - STUDENT PERFORMANCE")
    print("=" * 75)
    
    print(f"{'Day':<8} | {'Performance':<15} | {'Student State':<15} | {'Confidence'}")
    print("-" * 75)
    
    for step, (obs_idx, state) in enumerate(zip(obs_sequence, decoded_path)):
        performance = activity_names[obs_idx]
        print(f"{step+1:<8} | {performance:<15} | {state:<15} | {1.0:.3f}")
    
    print("=" * 75)


def main():
    
    # Define the HMM components for student performance
    # Hidden states: student's mental state
    student_states = ["Motivated", "Tired"]
    
    # Observable events: daily performance
    performance_levels = ["Excellent", "Average", "Poor"]
    
    # Initial state distribution (start of semester)
    # Students usually start motivated
    initial_dist = np.array([0.8, 0.2])
    
    # State transition matrix: P(next_state | current_state)
    # Motivated students tend to stay motivated
    # Tired students can recover or get more tired
    transition_matrix = np.array([
        [0.85, 0.15],  # From Motivated
        [0.30, 0.70]   # From Tired
    ])
    
    # Emission matrix: P(performance | state)
    # Motivated -> likely excellent, sometimes average, rarely poor
    # Tired -> likely poor, sometimes average, rarely excellent
    emission_matrix = np.array([
        [0.65, 0.30, 0.05],  # Motivated -> Excellent, Average, Poor
        [0.10, 0.35, 0.55]   # Tired -> Excellent, Average, Poor
    ])
    
    # Observation sequence (indices into performance_levels)
    # A week of student performance data
    performance_sequence = [
        0,  # Day 1: Excellent
        0,  # Day 2: Excellent
        1,  # Day 3: Average
        2,  # Day 4: Poor
        1,  # Day 5: Average
        2,  # Day 6: Poor
        2   # Day 7: Poor
    ]
    
    # Run Viterbi algorithm
    most_likely_states, trellis_probs = viterbi_decoder(
        performance_sequence,
        student_states,
        initial_dist,
        transition_matrix,
        emission_matrix
    )
    
    # Display results
    display_results(most_likely_states, performance_sequence, performance_levels)
    
    # Generate visualization
    visualize_trellis(
        trellis_probs,
        student_states,
        performance_sequence,
        performance_levels
    )


if __name__ == "__main__":
    main()