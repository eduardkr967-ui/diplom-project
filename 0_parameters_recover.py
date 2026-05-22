import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import savgol_filter

#Настощие параметры
a1_true = 0.7
b1_true = 0.8
epsilon1_true = 0.08

a2_true = 0.4
b2_true = 0.6
epsilon2_true = 0.16

g_true = 0.5

def fitzhugh_nagumo(t, y, I1_ext, I2_ext, a1, b1, epsilon1, a2, b2, epsilon2, g):
    U1, V1, U2, V2 = y
    dU1_dt = U1 - U1**3/3 - V1 + I1_ext(t) + g*(U2-U1)
    dV1_dt = epsilon1 * (U1 + a1 - b1 * V1)
    dU2_dt = U2 - U2 ** 3 / 3 - V2 + I2_ext(t) + g*(U1-U2)
    dV2_dt = epsilon2 * (U2 + a2 - b2 * V2)
    return [dU1_dt, dV1_dt, dU2_dt, dV2_dt]

#Внешний ток
def I1_ext(t):
    return 0.9

def I2_ext(t):
    return 0.7

t_span = (0, 2000)
t_eval = np.linspace(0, 2000, 20000000)
y0 = [0, 0, 0, 0]

solution = solve_ivp(fitzhugh_nagumo, t_span, y0, t_eval=t_eval, args=(I1_ext, I2_ext, a1_true, b1_true, epsilon1_true, a2_true, b2_true, epsilon2_true, g_true))


U1_real = solution.y[0][::1000]
V1_real = solution.y[1][::1000]
U2_real = solution.y[2][::1000]
V2_real = solution.y[3][::1000]
t = solution.t[::1000]

def stripe_algorithm(U1, U2, I1_ext, h, Delta, gamma):
    N = len(U1)

    theta = np.zeros(5)
    theta_old = np.zeros(5)

    for k in range(1, N - 2):

        D1 = (U1[k + 1] - U1[k]) / h
        D2 = (U2[k + 1] - U2[k]) / h
        D1p = (U1[k + 2] - U1[k + 1]) / h

        X_k = np.array([-D2 + D1,
                        U1[k]*h,
                        h,
                        (D1 - U1[k] + U1[k] ** 3 / 3 - I1_ext)*h,
                        h*(U1[k] - U2[k])
                        ])

        F1_k = -D1p + D1 + U1[k+1] - U1[k+1] ** 3 / 3 - U1[k] + U1[k] ** 3 / 3
        Y_k = F1_k

        e_k = Y_k - theta @ X_k
        theta_old = theta.copy()

        if abs(e_k) > Delta:
            norm_x_sq = X_k @ X_k
            if norm_x_sq > 0:
                gamma_k = gamma / norm_x_sq
                theta = theta + gamma_k * e_k * X_k

        theta4_from_relation = theta_old[0] * theta_old[3] / h

        alpha = 0.5
        theta[4] = (1 - alpha) * theta[4] + alpha * theta4_from_relation

    return theta

def recover_error(theta_true, theta_recov):
    err = np.zeros(5)
    for i in range(0,5):
        err[i] = abs((theta_recov[i] - theta_true[i])/theta_true[i])
    return err

h = t[1] - t[0]

theta_true = [np.zeros(5), np.zeros(5)]

theta_true[0][0] = float(g_true*h)
theta_true[0][1] = epsilon1_true
theta_true[0][2] = epsilon1_true*a1_true
theta_true[0][3] = epsilon1_true*b1_true
theta_true[0][4] = epsilon1_true*b1_true*g_true

theta_true[1][0] = float(g_true*h)
theta_true[1][1] = epsilon2_true
theta_true[1][2] = epsilon2_true*a2_true
theta_true[1][3] = epsilon2_true*b2_true
theta_true[1][4] = epsilon2_true*b2_true*g_true

print(theta_true[0].round(3), " - Требуемый theta (1)")
print(theta_true[1].round(3), " - Требуемый theta (2)")

noise_level = 0.005

R = 1000
err = np.zeros(10)
for i in range(0, R):
    if(i % 100 == 0):
        print(i//10,"%")
    theta_recov = stripe_algorithm(U1_real, U2_real, I1_ext(0), h, 0, 0.03)
    err[0:5] += recover_error(theta_true[0], theta_recov)

    theta_recov = stripe_algorithm(U2_real, U1_real, I2_ext(0), h, 0, 0.03)
    err[5:10] += recover_error(theta_true[1], theta_recov)
err /= R

print(err * 100, " - Средние Процентные Отклонения")

err = np.zeros(10)
for i in range(0, R):
    if (i % 100 == 0):
        print(i//10,"%")
    U1_measured = U1_real + np.random.uniform(-noise_level, noise_level, len(U1_real))
    U1_measured = savgol_filter(U1_measured, window_length=11, polyorder=3)

    U2_measured = U2_real + np.random.uniform(-noise_level, noise_level, len(U2_real))
    U2_measured = savgol_filter(U2_measured, window_length=11, polyorder=3)

    theta_recov = stripe_algorithm(U1_measured, U2_measured, I1_ext(0), h, 0.01, 0.03)
    err[0:5] += recover_error(theta_true[0], theta_recov)

    theta_recov = stripe_algorithm(U2_measured, U1_measured, I2_ext(0), h, 0.01, 0.03)
    err[5:10] += recover_error(theta_true[1], theta_recov)
err /= R

print(err * 100, " - Средние Процентные Отклонения (с шумом 0.5%, Delta = 0.01, gamma = 0.03)")

