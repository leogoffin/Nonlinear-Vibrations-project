import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from scipy.optimize import root
from general_functions_and_parameters import *


from Part3 import hbm_pseudo_arclength

def poincare_error(q, qdot, q_prev, qdot_prev, omega):
    return np.sqrt(np.sum((q-q_prev)**2 + (qdot-qdot_prev)**2/omega**2))

def newmark_step(q, qdot, qddot, t, dt, f, beta=0.25, gamma=0.5):
    q = np.array(q, dtype=float)
    qdot = np.array(qdot, dtype=float)
    qddot = np.array(qddot, dtype=float)

    q_pred = q + dt*qdot + dt**2*(0.5-beta)*qddot
    qdot_pred = qdot + dt*(1-gamma)*qddot

    def residual(a):
        q_new = q_pred + beta*dt**2*a
        qdot_new = qdot_pred + gamma*dt*a
        f_nl = [k4 * q[0]**4,k3 * q[1]**3]
        return M@a + C@qdot_new + K@q_new + f_nl(q_new, qdot_new) - f(t+dt)

    sol = root(residual, qddot)

    if not sol.success:
        raise RuntimeError(sol.message)

    qddot_new = sol.x
    qdot_new = qdot_pred + gamma*dt*qddot_new
    q_new = q_pred + beta*dt**2*qddot_new

    return q_new, qdot_new, qddot_new

def check_branch(q1, q2,F0,omega, verbose=False):
    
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

def plot_bassin(f, figure_dir, signals_dir):

    data = np.load(Path(signals_dir) / f"basin_of_attraction_{f}.npz")

    branch = data["branch"]
    q1s = data["q1s"]
    q2s = data["q2s"]

    colors = ["black", "blue", "green", "red"]
    labels = ["Solver failure", "Branch 1", "Branch 2", "Branch 3"]

    cmap = ListedColormap(colors)
    norm = BoundaryNorm([-1.5, 0.5, 1.5, 2.5, 3.5], cmap.N)

    fig, ax = plt.subplots(figsize=(7,6))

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

def compute_bassin(F0, f, signals_dir):

    # --------------------------------
    # Simulation parameters
    # --------------------------------

    omega = f*2*np.pi
    T = 2*np.pi/omega

    n_steps = 25
    tol = 1e-3

    dt = T/n_steps

    # --------------------------------
    # HBM solutions
    # --------------------------------

    result = hbm_pseudo_arclength(F0=F0, omega0=30.0, omegamax=300, n_harmonics=5, n_steps=5000, ds=0.02)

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

    n = 100

    q1s = np.linspace(-0.2,0.2,n)
    q2s = np.linspace(-0.12,0.12,n)

    branch = np.full((n,n), -2, dtype=np.int16)

    start_time = time.perf_counter()

    for i in range(len(q1s)):
        for j in range(len(q2s)):
            branch[i,j] = check_branch(q1s[i], q2s[j],F0,omega)

            completed = i*n+j+1
            progress = completed/n**2
            elapsed = time.perf_counter()-start_time
            remaining = elapsed*(1-progress)/progress

            remaining_str = str(timedelta(seconds=int(remaining)))

            print(f"\rProgress: {100*progress:6.2f} % | Remaining: {remaining_str}", end="", flush=True)

    np.savez_compressed(
        Path(signals_dir) / f"basin_of_attraction_{f}.npz",
        branch=branch, q1s=q1s, q2s=q2s, F0=F0, f=f,
        solutions=solutions, dt=dt, tol=tol,
    )