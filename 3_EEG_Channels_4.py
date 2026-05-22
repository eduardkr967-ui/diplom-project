import os
import warnings
from itertools import combinations

import mne
import numpy as np
from scipy.signal import savgol_filter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone

import copy

import ctypes

ctypes.windll.kernel32.SetThreadExecutionState(
    0x80000002
)

warnings.filterwarnings('ignore', message='Highpass cutoff frequency.*')
warnings.filterwarnings('ignore', message='Channel names.*')

def load_and_plot_gdf(file_path, plot_channels):
    raw = mne.io.read_raw_gdf(file_path, preload=True, verbose=False)

    picks = []
    for ch in plot_channels:
        if ch in raw.ch_names:
            picks.append(raw.ch_names.index(ch))

    events, event_dict = mne.events_from_annotations(raw, verbose=False)

    time_gasps = np.column_stack(
        (events[(events[:,2]==7) | (events[:,2]==8)][:, 0] + 125,
         events[(events[:,2]==7) | (events[:,2]==8)][:, 0] + 125+125+250,
         events[(events[:,2]==7) | (events[:,2]==8)][:, 2]))

    data = [None] * int(len(time_gasps))
    for i in range(0,int(len(time_gasps))):
        data[i], _ = raw[picks, time_gasps[i, 0]:time_gasps[i, 1]]

    return data, time_gasps[:, 2]

def stripe_algorithm(theta, U1, U2, I1_ext, h, Delta, gamma):
    N = len(U1)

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

def dataset(data1, data2, hand_data, delta, gamma, window_length):
    data1 = copy.deepcopy(data1)
    data2 = copy.deepcopy(data2)
    hand_data = copy.deepcopy(hand_data)

    features_list = []
    labels_list = []
    h = 2000 / 500

    for i in range(0, len(data1)):
        data1[i][0] = data1[i][0] / max(data1[i][0])
        data1[i][0] = savgol_filter(data1[i][0], window_length=window_length, polyorder=3)
        data1[i][1] = data1[i][1] / max(data1[i][1])
        data1[i][1] = savgol_filter(data1[i][1], window_length=window_length, polyorder=3)
        data2[i][0] = data2[i][0] / max(data2[i][0])
        data2[i][0] = savgol_filter(data2[i][0], window_length=window_length, polyorder=3)
        data2[i][1] = data2[i][1] / max(data2[i][1])
        data2[i][1] = savgol_filter(data2[i][1], window_length=window_length, polyorder=3)
        theta = np.zeros(20)
        theta_local = [np.zeros(5) for _ in range(4)]
        theta_local[0] = stripe_algorithm(theta_local[0], data1[i][0], data1[i][1], 0.6, h, delta, gamma)
        theta_local[1] = stripe_algorithm(theta_local[1], data1[i][1], data1[i][0], 0.6, h, delta, gamma)
        theta_local[2] = stripe_algorithm(theta_local[2], data2[i][0], data2[i][1], 0.6, h, delta, gamma)
        theta_local[3] = stripe_algorithm(theta_local[3], data2[i][1], data2[i][0], 0.6, h, delta, gamma)
        theta[0:5] = theta_local[0][0:5]
        theta[5:10] = theta_local[1][0:5]
        theta[10:15] = theta_local[2][0:5]
        theta[15:20] = theta_local[3][0:5]
        features_list.append(theta * 10000)

        if (hand_data[i] == 7):  # Левая
            labels_list.append(0)
        elif (hand_data[i] == 8):  # Правая
            labels_list.append(1)
        else:
            print("ERROR")

    X = np.array(features_list)
    y = np.array(labels_list)

    return X, y

def validate(model, X, y):
    val_index = int(len(X) * 0.5)
    end_index = int(len(X) * 0.75)

    X_train = X[:val_index]
    X_val = X[val_index:end_index]
    y_train = y[:val_index]
    y_val = y[val_index:end_index]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)

    model_clone = clone(model)
    model_clone.fit(X_train_scaled, y_train)
    y_pred = model_clone.predict(X_val_scaled)

    return accuracy_score(y_val, y_pred)

def test(model, X, y):
    end_index = int(len(X) * 0.75)

    X_train = X[:end_index]
    X_test = X[end_index:]
    y_train = y[:end_index]
    y_test = y[end_index:]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model_clone = clone(model)
    model_clone.fit(X_train_scaled, y_train)
    y_pred = model_clone.predict(X_test_scaled)

    return [accuracy_score(y_test, y_pred), precision_score(y_test, y_pred), recall_score(y_test, y_pred), f1_score(y_test, y_pred), roc_auc_score(y_test, y_pred)]

def result_validation(model, file_path, plot_channels):
    Delta = [0.005, 0.01]
    Gamma = [0.0005, 0.001]
    Best_Percent = -1
    Best_delta = -1
    Best_gamma = -1
    for delta in Delta:
        for gamma in Gamma:
            Percent = 0
            for i in range(9):
                data1, hand_data = load_and_plot_gdf(file_path[i], plot_channels[0])
                data2, _ = load_and_plot_gdf(file_path[i], plot_channels[1])
                X, y = dataset(data1, data2, hand_data, delta, gamma, 11)
                report = validate(model, X, y)
                Percent += report
            Percent /= 9

            if Percent > Best_Percent:
                Best_Percent = Percent
                Best_delta = delta
                Best_gamma = gamma
    return Best_delta, Best_gamma

def result(model, file_path, plot_channels):
    delta, gamma = result_validation(model, file_path, plot_channels)

    Percent = np.zeros(5)
    for i in range(9):
        data1, hand_data = load_and_plot_gdf(file_path[i], plot_channels[0])
        data2, _ = load_and_plot_gdf(file_path[i], plot_channels[1])
        X, y = dataset(data1, data2, hand_data, delta, gamma, 11)
        report = test(model, X, y)
        Percent += report
    Percent /= 9
    print(plot_channels)
    print(Percent)
    print(delta, gamma)
    print("")

base_path = r"C:\Users\Eyler\BCICIV_2a_gdf"

file_path = [[None] for _ in range(9)]

for i in range(9):
    filename = f"A{i+1:02d}T.gdf"
    file_path[i] = os.path.join(base_path, filename)

Channels = [['EEG-2', 'EEG-C4'], ['EEG-3', 'EEG-C4'], ['EEG-6', 'EEG-13'], ['EEG-1', 'EEG-C4'], ['EEG-3', 'EEG-13']]

for a, b in combinations(Channels, 2):
    plot_channels = [a, b]
    result(LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced'), file_path, plot_channels)