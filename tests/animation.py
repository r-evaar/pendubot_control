import numpy as np
from src.solver import discretize
from src.controllers import ControllerParams, LQR, iLQR, DDP
from src.correction import run_controller

def u_clockwise(x_k, theta_g=2.0, k_p=20.0):
    # Drive the shoulder anticlockwise toward 2 rad/s 
    # using angular velocity feedback with simple P control.
    return k_p * (theta_g - x_k[2]) 

def x_example_pendubot(model, T=10.0, dt=0.02, tilt=np.pi/180):
    F = discretize(model.dynamics, dt)
    N = int(T / dt)
    x = np.empty((N, 4))
    u = np.empty((N, 1))
    x[0] = np.array([np.pi+tilt, 0.0, 0.0, 0.0])
    # No input half time (free fall from tilt position):
    for k in range(N // 2 - 1):
        u[k] = 0.0
        x[k + 1] = F(x[k], u[k])
    # Then apply a clockwise torque to drive the shoulder toward 2 rad/s:
    for k in range(N // 2 - 1, N - 1):
        u[k] = u_clockwise(x[k])
        x[k + 1] = F(x[k], u[k])
    u[N - 1] = 0.0  # No input at the final time step
    return x, u, dt


def x_example_controllers(model, T=2.0, dt=0.02, tilt=np.pi/180, *, params=None, initial_u=None):
    if params is None:
        params = ControllerParams(Q=np.diag([10., 10., 1., 1.]), Q_N=100*np.eye(4),
                                  R=np.array([[0.1]]), N=int(T/dt), dt=dt)
    print(f'T={params.N*params.dt:g}s, tilt={np.rad2deg(tilt):g}deg')
    xg = np.array([np.pi, 0., 0., 0.])
    x0 = xg + np.array([tilt, 0., 0., 0.])
    # Use the supplied seed, then LQR if valid, then zero.
    runs = {}
    for controller in (LQR, iLQR, DDP):
        instance = controller(model, params=params)
        name = controller.__name__
        inputs = (x0, xg)
        if controller is not LQR and initial_u is not None:
            inputs = (*inputs, initial_u)
        run = run_controller(instance, *inputs, seed=runs.get('LQR'))
        if run is not None: runs[name] = run
    return runs
