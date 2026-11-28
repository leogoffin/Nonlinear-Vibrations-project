#==================================================

# AERO0035-1 Nonlinear Vibrations of Aerospace Structures
# Part 3 : Simulate
# 2026-2027 Project
# Authors: Leo Goffin, Emmanuelle Henrion, Anaelle Sohier

#==================================================

from general_functions_and_parameters import *

#--------------------------------
# NLFR computation (3a)
#--------------------------------
def hbm_pseudo_arclength(F0,
                         omega0, omegamax,
                         n_harmonics=5,
                         n_samples=128,
                         n_steps=300, ds=0.02,
                         ds_min=1e-6, ds_max=0.2,
                         stability = False):

    def f_ext(omega, t, F0):
        F = np.zeros((len(t), 2))
        F[:, 0] = F0 * np.cos(omega * t)
        return F

    ndof = M.shape[0]
    nc = 2 * n_harmonics + 1
    theta = 2 * np.pi * np.arange(n_samples) / n_samples

    """
    Fourier decomposition : 

    """
    Phi = np.zeros((n_samples, nc))
    Phi[:, 0] = 0.5
    for k in range(1, n_harmonics + 1):
        Phi[:, 2*k - 1] = np.sin(k * theta)
        Phi[:, 2*k] = np.cos(k * theta)

    """
    Differentiation matrix : 

    """
    def D_matrix(omega):
        D = np.zeros((nc, nc))
        for k in range(1, n_harmonics + 1):
            D[2*k-1, 2*k] = -k * omega
            D[2*k, 2*k-1] = k * omega
        return D

    """
    Floquet stability : 
    
    """
    def floquet_stability(z, omega):
        Z = z.reshape(nc, ndof)
        q = Phi @ Z
        qdot = Phi @ D_matrix(omega) @ Z

        T = 2 * np.pi / omega
        dt = T / n_samples
        h = 1e-7
        I = np.eye(ndof)

        monodromy = np.eye(2 * ndof)

        # Nonlinear force Jacobians at all time samples
        Knl = np.stack([(F_nl(q + h*e, qdot) - F_nl(q - h*e, qdot))/(2*h) for e in I], axis=-1)
        Cnl = np.stack([(F_nl(q, qdot + h*e) - F_nl(q, qdot - h*e))/(2*h) for e in I], axis=-1)

        for i in range(n_samples):
            j = (i + 1) % n_samples
            A = np.block([[np.zeros((ndof, ndof)), I],
                          [-np.linalg.solve(M, K + (Knl[i] + Knl[j])/2),
                           -np.linalg.solve(M, C + (Cnl[i] + Cnl[j])/2)]])
            monodromy = expm(A * dt) @ monodromy

        multipliers = np.linalg.eigvals(monodromy)
        exponents = np.log(multipliers.astype(complex)) / T

        return np.max(exponents.real) < 0
    
    """
    HBM residual : 

    """
    def residual(z, omega):
        Z = z.reshape(nc, ndof)
        D = D_matrix(omega)
        q = Phi @ Z
        qdot = Phi @ D @ Z
        qddot = Phi @ D @ D @ Z
        r = qddot @ M.T + qdot @ C.T + q @ K.T
        r += F_nl(q, qdot) - f_ext(omega, theta / omega,F0)
        R = 2 / n_samples * Phi.T @ r
        R[0] *= 2
        return R.ravel()

    # Find the 2 first points of the branch by guessing
    z1 = least_squares(lambda z: residual(z, omega0), np.zeros(nc * ndof)).x # initial guess full of 0
    z2 = least_squares(lambda z: residual(z, omega0 + ds_min), z1).x         # next guess is the previous solution
    previous = np.r_[z1, omega0]
    current  = np.r_[z2, omega0 + ds_min]
    branch   = [previous.copy(), current.copy()]
    if stability : 
        stable = [floquet_stability(z1, omega0),floquet_stability(z2, omega0 + ds_min)]
    else : 
        stable = [True,True]

    for _ in range(n_steps):

        # Normal tangent to the branch
        tangent = current - previous
        tangent /= np.linalg.norm(tangent)

        """
        Pseudo arc-length : 
        Follows the branch to find solutions to the HB problem
        """
        max_its = 10
        for _ in range(max_its):
            predictor = current + ds * tangent

            def res_on_perpendicular(y):
                z, omega = y[:-1], y[-1]
                balance = residual(z, omega)
                arc = np.dot(y - predictor, tangent)
                return np.r_[balance, arc]

            sol = least_squares(res_on_perpendicular, predictor, max_nfev=100)
            error = np.max(np.abs(res_on_perpendicular(sol.x)))

            if sol.success and error < 1e-6 and sol.x[-1] > 0:
                break

            ds *= 0.5  # Correction failed: try a shorter step
            if ds < ds_min:
                print('Continuation stopped: ds below ds_min.')
                break

        if ds < ds_min:
            break

        previous, current = current, sol.x
        branch.append(current.copy())
        if stability :
            stable.append(floquet_stability(current[:-1], current[-1]))
        else :
            stable.append(True)

        """
        Adapatative step size :
            if convergence is slow : reduce step size
            if convergence is fast : increase step size
        """
        if sol.nfev >= 6 :
            ds = max(ds_min, ds * 0.5)  
        elif sol.nfev <= 4 :
            ds = min(ds_max, ds * 1.2)  

        # Maximum frequency
        if current[-1] >= omegamax:
            break

    branch = np.asarray(branch)
    omega = branch[:, -1]
    coeffs = branch[:, :-1].reshape(-1, nc, ndof)
    q = np.array([Phi @ Z for Z in coeffs])

    # Peak to peak amplitude/2 
    amplitude = (q.max(axis=1) - q.min(axis=1)) / 2

    return {'omega': omega,
            'frequency_hz': omega / (2 * np.pi),
            'amplitude': amplitude,
            'stable': np.asarray(stable, dtype=bool)}


#--------------------------------
# NNM computation (3b-3c)
#--------------------------------

def nnm_pseudo_arclength(mode, A0=0.0005, Amax=0.25,
                         n_harmonics=5, n_samples=128,
                         n_steps=5000, ds=0.02,
                         ds_min=1e-6, ds_max=0.2):

    ndof = M.shape[0]
    nc = n_harmonics + 1
    theta = 2 * np.pi * np.arange(n_samples) / n_samples

    """
    Fourier decomposition:
    Only cosine harmonics are necessary
    """
    Phi = np.zeros((n_samples, nc))
    Phi[:, 0] = 0.5

    for k in range(1, nc):
        Phi[:, k] = np.cos(k * theta)

    """
    HBM residual:
    No damping, no external force.
    Frequency is unknown.
    """
    def residual(z, omega):
        Z = z.reshape(nc, ndof)

        q = Phi @ Z
        qddot = Phi @ (-(np.arange(nc) * omega)[:, None]**2 * Z)

        Fnl = np.zeros_like(q)
        Fnl[:, 0] = k4 * q[:, 0]**4
        Fnl[:, 1] = k3 * q[:, 1]**3

        r = qddot @ M.T + q @ K.T + Fnl

        R = 2 / n_samples * Phi.T @ r
        R[0] *= 2

        return R.ravel()

    """
    Initial guess from the linear modes
    """
    eigenvalues, eigenvectors = eigh(K, M)
    omega_linear = np.sqrt(eigenvalues[mode])
    shape = eigenvectors[:, mode] / eigenvectors[0, mode]

    """
    Find the first two points by prescribing
    the first cosine coefficient of DOF 1.
    """
    def first_point(A, guess):

        def equations(y):
            z, omega = y[:-1], y[-1]
            return np.r_[residual(z, omega), z[ndof] - A]

        sol = least_squares(equations, guess, xtol=1e-12,
                            ftol=1e-12, gtol=1e-12)

        return sol.x

    Z0 = np.zeros((nc, ndof))
    Z0[1] = A0 * shape

    guess = np.r_[Z0.ravel(), omega_linear]

    previous = first_point(A0, guess)
    current = first_point(1.2 * A0, previous)
    branch = [previous.copy(), current.copy()]

    for _ in range(n_steps):

        # Unit tangent to the branch
        tangent = current - previous
        tangent /= np.linalg.norm(tangent)

        """
        Pseudo-arclength continuation
        """
        converged = False

        for _ in range(10):
            predictor = current + ds * tangent

            def res_on_perpendicular(y):
                z, omega = y[:-1], y[-1]
                balance = residual(z, omega)
                arc = np.dot(y - predictor, tangent)
                return np.r_[balance, arc]

            sol = least_squares(res_on_perpendicular, predictor,
                                max_nfev=100)

            error = np.max(np.abs(res_on_perpendicular(sol.x)))

            if sol.success and error < 1e-6 and sol.x[-1] > 0:
                converged = True
                break

            ds *= 0.5

            if ds < ds_min:
                break

        if not converged:
            print(f"NNM {mode+1}: continuation stopped")
            break

        previous, current = current, sol.x
        branch.append(current.copy())

        """
        Adaptive step size
        """
        if sol.nfev >= 15:
            ds = max(ds_min, ds * 0.5)

        elif sol.nfev <= 5:
            ds = min(ds_max, ds * 1.2)

        # Maximum amplitude
        Z = current[:-1].reshape(nc, ndof)
        q = Phi @ Z
        amplitude = (q.max(axis=0) - q.min(axis=0)) / 2

        if amplitude[0] >= Amax:
            break

    branch = np.asarray(branch)
    omega = branch[:, -1]
    coeffs = branch[:, :-1].reshape(-1, nc, ndof)

    q = np.array([Phi @ Z for Z in coeffs])
    amplitude = (q.max(axis=1) - q.min(axis=1)) / 2

    return {'omega': omega,
            'frequency_hz': omega / (2*np.pi),
            'amplitude': amplitude}

#--------------------------------
# basin of attraction computation (3e)
#--------------------------------


def check_branch(q1, q2,F0,omega,solutions,n_steps = 25,n_periods = 200,tol = 1e-3, verbose=False):

    T = 2*np.pi/omega
    dt = T/n_steps

    def force(t):
        return np.array([F0*np.cos(omega*t), 0.0])

    q = np.array([q1, q2], dtype=float)
    qdot = np.zeros(2)
    qddot = np.linalg.solve(M, force(0)-C@qdot-K@q-f_nl(q, qdot))

    for period in range(n_periods):

        q_prev = q.copy()
        qdot_prev = qdot.copy()

        q_min = q.copy()
        q_max = q.copy()

        for i in range(n_steps):

            t = (period*n_steps+i)*dt

            try:
                q, qdot, qddot = newmark_step(q, qdot, qddot, t, dt, force)
            except RuntimeError:
                return -1

            if not np.all(np.isfinite(q)):
                return -1

            q_min = np.minimum(q_min, q)
            q_max = np.maximum(q_max, q)

        error = poincare_error(q, qdot, q_prev, qdot_prev, omega)

        if error < tol:

            amplitude = (q_max-q_min)/2

            distances = np.linalg.norm(solutions-amplitude, axis=1)
            branch = np.argmin(distances)+1

            if verbose:
                print(f"Convergence reached after {period+1} periods")
                print(f"Poincare error: {error:.3e} m")
                print(f"Branch {branch} reached")
                print(f"q1 amplitude (Newmark): {amplitude[0]:.6f} m")
                print(f"q1 amplitude (HBM): {solutions[branch-1,0]:.6f} m")
                print(f"Amplitude matching error: {distances[branch-1]:.3e} m")

            return branch

    return 0

def compute_basin(F0, f, signals_dir,n_steps = 25, res = 100):

    # --------------------------------
    # HBM solutions
    # --------------------------------

    omega = f*2*np.pi
    T = 2*np.pi/omega
    dt = T/n_steps

    result = hbm_pseudo_arclength(F0=F0, omega0=30.0, omegamax=300, n_harmonics=5, n_steps=5000, ds=0.02)
    print("nlfr")
    freqs = result["frequency_hz"]
    amplitudes = result["amplitude"]
    solutions = []

    for i in range(len(freqs)-1):
        if freqs[i] == f:
            solutions.append(amplitudes[i])
        elif (freqs[i]-f)*(freqs[i+1]-f) < 0:
            alpha = (f-freqs[i])/(freqs[i+1]-freqs[i])
            amp = amplitudes[i] + alpha*(amplitudes[i+1]-amplitudes[i])
            solutions.append(amp)

    solutions = np.array(solutions)
    solutions = solutions[np.argsort(solutions[:,0])]

    print("\nAvailable HBM solutions:")
    for i, amp in enumerate(solutions):
        print(f"Branch {i+1}: q1 = {amp[0]:.6f} m, q2 = {amp[1]:.6f} m")

    # --------------------------------
    # Basin of attraction
    # --------------------------------


    q1s = np.linspace(-0.2,0.2,res)
    q2s = np.linspace(-0.12,0.12,res)

    branch = np.full((res,res), -2, dtype=np.int16)

    start_time = time.perf_counter()

    for i in range(len(q1s)):
        for j in range(len(q2s)):
            branch[i,j] = check_branch(q1s[i], q2s[j],F0,omega,solutions,n_steps)

            completed = i*res+j+1
            progress = completed/res**2
            elapsed = time.perf_counter()-start_time
            remaining = elapsed*(1-progress)/progress

            remaining_str = str(timedelta(seconds=int(remaining)))

            print(f"\rProgress: {100*progress:6.2f} % | Remaining: {remaining_str}", end="", flush=True)

    np.savez_compressed(
        Path(signals_dir) / f"basin_of_attraction_{f}.npz",
        branch=branch, q1s=q1s, q2s=q2s, F0=F0, f=f,
        solutions=solutions, dt=dt, tol=tol,
    )

"""
PLOTS
"""

# 3a
def plot_NLFR(F0, figure_dir):

    result = hbm_pseudo_arclength(F0=F0, omega0=30.0, omegamax=300, n_harmonics=5, n_steps=5000, ds=0.02,stability=True)

    f = result["frequency_hz"]
    stable = result["stable"]

    # Stability changes
    folds = np.where(stable[1:] != stable[:-1])[0]
    f_fold = (f[folds] + f[folds+1])/2
    f_plot = np.insert(f, folds+1, f_fold)
    stable_plot = np.insert(stable, folds+1, True)
    unstable_plot = np.insert(~stable, folds+1, True)

    for dof in range(2):
        setfig()

        A = result["amplitude"][:, dof]
        A_fold = (A[folds] + A[folds+1])/2
        A_plot = np.insert(A, folds+1, A_fold)

        plt.plot(f_plot, np.where(stable_plot, A_plot, np.nan), color="C0", linestyle="-", label="Stable")
        plt.plot(f_plot, np.where(unstable_plot, A_plot, np.nan), color="C0", linestyle="--", label="Unstable")
        plt.scatter(f_fold, A_fold, facecolors="white", edgecolors="black", s=40, zorder=5, label="Fold")
        plt.xlabel("Frequency (Hz)")
        plt.ylabel("Displacement amplitude (m)")
        plt.xlim(min(f), max(f))
        plt.ylim(0)
        plt.legend()

        savefig(f"NLFR_{dof+1}.pdf", figure_dir)

#3b-3c
def plot_NNM(F0,figure_dir):
    result = hbm_pseudo_arclength(F0 = F0,omega0=30.0, omegamax=300, n_harmonics=5, n_steps=5000, ds=0.02)
    NNMs = [0,0]
    for mode in range(2):
        NNMs[mode] = nnm_pseudo_arclength(mode)

    for dof in range(2):
        setfig()
        plt.plot(result['frequency_hz'], result['amplitude'][:, dof])
        for mode in range(2):

            plt.plot(NNMs[mode]["frequency_hz"],NNMs[mode]['amplitude'][:, dof],linestyle = '--')

        plt.xlabel('Frequency (Hz)')
        plt.ylabel('Displacement amplitude (m)')
        plt.xlim(min(result["frequency_hz"]),max(result["frequency_hz"]))
        plt.ylim(0,0.3*F0/100)
        savefig(f"NNM_{dof+1}.pdf",figure_dir)

    setfig()
    for mode in range(2):
        NNM = NNMs[mode]
        ratio = NNM['amplitude'][:, 0] / NNM['amplitude'][:, 1]
        if mode == 1 : ratio *= -1
        plt.plot(NNM['amplitude'][:, 0], ratio,label=f'NNM {mode+1}')

    plt.axhline(1, color='black', linestyle='--',label='LNM 1',alpha = 0.6)
    plt.axhline(-1, color='black', linestyle='-.',label='LNM 2',alpha = 0.6)
    plt.xlabel(r'Initial displacement q1 (m)')
    plt.ylabel(r'$A_1/A_2$')
    plt.legend()
    savefig("mode_shapes.pdf",figure_dir)

# 3d
def plot_comparison_sinesweep(F0,mat_file,figure_dir,direction = "forward"):
    result = hbm_pseudo_arclength(F0 = F0,omega0=30.0, omegamax=300, n_harmonics=5, n_steps=5000, ds=0.02)
    t, q, v, a, force = loadmat(mat_file) 
    f = np.linspace(6,40,len(t)) if direction == "forward" else np.linspace(40,6,len(t))
    q = np.asarray(q, dtype=float)

    setfig()
    plt.plot(result["frequency_hz"], result["amplitude"][:, 0], label="NLFR", linewidth=2)
    plt.plot(f,q[:,0],label = "Sine sweep", alpha = 0.5)
    plt.xlabel("Frequency (Hz)")
    plt.ylabel("DOF 1 displacement amplitude")
    plt.xlim(6,40)
    plt.ylim(0)
    plt.legend()
    savefig("comp_sinesweep_"+ direction + ".pdf",figure_dir)

# 3e
def plot_basin(f, figure_dir, signals_dir):

    data = np.load(Path(signals_dir) / f"basin_of_attraction_{f}.npz")

    branch = data["branch"]
    q1s = data["q1s"]
    q2s = data["q2s"]

    colors = ["black", "blue", "green", "red"]
    labels = ["Solver failure", "Branch 1", "Branch 2", "Branch 3"]

    cmap = ListedColormap(colors)
    norm = BoundaryNorm([-1.5, 0.5, 1.5, 2.5, 3.5], cmap.N)

    fig, ax = plt.subplots(figsize=(8,5))

    ax.pcolormesh(q1s, q2s, branch.T, cmap=cmap, norm=norm, shading="nearest")

    handles = [Patch(facecolor=c, label=l) for c, l in zip(colors, labels)]

    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02,0.5), frameon=False, handlelength=1.5, handleheight=1.5, labelspacing=1.2)

    ax.set_xlabel(r"$q_1(0) (m)$")
    ax.set_ylabel(r"$q_2(0) (m)$")
    ax.set_title("Basin of attraction")

    plt.tight_layout()
    fig.savefig(Path(figure_dir) / f"basin_of_attraction_heatmap_{f}.pdf", format="pdf")
    fig.savefig(Path(figure_dir) / f"basin_of_attraction_heatmap_{f}.png", format="png", dpi=180)
    plt.close(fig)