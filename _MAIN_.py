#==================================================

# AERO0035-1 Nonlinear Vibrations of Aerospace Structures
# Main code
# 2026-2027 Project
# Authors: Leo Goffin, Emmanuelle Henrion, Anaelle Sohier

#==================================================

from general_functions_and_parameters import *
import Part2 as Q2
import Part3 as Q3

project_dir = Path(__file__).resolve().parent
figure_dir = project_dir.parent / "Figs"
figure_dir_Q2 = figure_dir / "Q2"
figure_dir_Q3 = figure_dir / "Q3"
signals_path = project_dir.parent / "Signals" 

do_Q2 = False
do_Q3 = False
do_compute_basin = True

def main():
    set_plot_params(20)

    
   

    if do_Q2 :
        t, q, q_dot, q_ddot, f_ext= loadmat(signals_path / "G7_exp2_1.mat")
        print_signal(t, q, q_dot, q_ddot, f_ext)
        plot_signal(t, q, q_dot, q_ddot, f_ext, figure_dir_Q2)
    
        print(f"Original samples: {len(t)}")
    
        step = 50
        exploration_degree = 5
        
        t = t[::step]
        q = q[::step]
        q_dot = q_dot[::step]
        q_ddot = q_ddot[::step]
        f_ext = f_ext[::step]

        f_nl = Q2.calculate_residual_forces(q, q_dot, q_ddot, f_ext)

        #Q2a
        Q2.detect_nonlinearity(t, f_nl, figure_dir_Q2)

        #Q2b
        Q2.characterize_nonlinearity(t, q, q_dot, q_ddot, f_nl, figure_dir_Q2)

        #Q2c-I: explore all polynomial candidates
        Q2.explore_all_nonlinearities(q, q_dot, f_nl, exploration_degree, figure_dir_Q2)
        
        selected_terms = [("mass2", "q", 3),
                        ("mass2", "q", 5),
                        ("mass1", "q", 4)]
        

        #Q2c-II: fit physically selected terms
        predicted, coefficients, contributions, n_train = Q2.fit_model(q, q_dot, f_nl, selected_terms)

        #Q2c: validation
        Q2.plot_rfs_validation(q, f_nl, predicted, n_train, figure_dir_Q2)
        Q2.plot_term_contributions(t, f_nl, predicted, figure_dir_Q2)
    
    if do_Q3 : 
        # Q3a : Non-Linear Frequency Response
        F0 = 100
        Q3.plot_NLFR(F0,figure_dir_Q3)

        # Q3b-Q3c : Non-linear Normal Modes
        Q3.plot_NNM(F0,figure_dir_Q3) 

        # Q3d : Superposition with sinesweep
        forward_sweep = signals_path / "G7_exp2_1.mat"
        Q3.plot_comparison_sinesweep(F0,forward_sweep,figure_dir_Q3,direction = "forward")

        backward_sweep = signals_path / "G7_exp2_2.mat"
        Q3.plot_comparison_sinesweep(F0,backward_sweep,figure_dir_Q3,direction = "backward")
    
    F0 = 100
    # Q3e : basin of attraction
    basin_frequencies = [29.5] #19
    for basin_frequency in basin_frequencies:
        if do_compute_basin :
            Q3.compute_basin(F0, basin_frequency , signals_path)
        Q3.plot_basin(basin_frequency, figure_dir_Q3, signals_path)

    return 


if __name__ == "__main__":
    main()

