import os
import warnings

import mne
import numpy as np
from scipy.signal import savgol_filter
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.neighbors import NearestCentroid, KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone
from sklearn.svm import SVC
from xgboost import XGBClassifier
import copy

import ctypes

ctypes.windll.kernel32.SetThreadExecutionState(
    0x80000002
)

warnings.filterwarnings('ignore', message='Highpass cutoff frequency.*')

def load_and_plot_gdf(file_path, left = 10, right = 11):
    raw = mne.io.read_raw_gdf(file_path, preload=True, verbose=False)

    events, event_dict = mne.events_from_annotations(raw, verbose=False)

    time_gasps = np.column_stack(
        (events[(events[:,2]==left) | (events[:,2]==right)][:, 0] + 125,
         events[(events[:,2]==left) | (events[:,2]==right)][:, 0] + 500,
         events[(events[:,2]==left) | (events[:,2]==right)][:, 2]))

    data = [None] * int(len(time_gasps))
    for i in range(0,int(len(time_gasps))):
        data[i], _ = raw[:, time_gasps[i, 0]:time_gasps[i, 1]]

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

def dataset(data, hand_data, delta, gamma, window_length):
    data = copy.deepcopy(data)
    hand_data = copy.deepcopy(hand_data)

    features_list = []
    labels_list = []
    h = 4

    for i in range(0, len(data)):
        data[i][0] = data[i][0] / max(data[i][0])
        data[i][0] = savgol_filter(data[i][0], window_length=window_length, polyorder=3)
        data[i][1] = data[i][1] / max(data[i][1])
        data[i][1] = savgol_filter(data[i][1], window_length=window_length, polyorder=3)
        data[i][2] = data[i][2] / max(data[i][2])
        data[i][2] = savgol_filter(data[i][2], window_length=window_length, polyorder=3)
        theta = np.zeros(10)
        theta_local = [np.zeros(5) for _ in range(2)]
        theta_local[0] = stripe_algorithm(theta_local[0], data[i][0], data[i][2], 0.6, h, delta, gamma)
        theta_local[1] = stripe_algorithm(theta_local[1], data[i][2], data[i][0], 0.6, h, delta, gamma)
        theta[0:5] = theta_local[0][0:5]
        theta[5:10] = theta_local[1][0:5]
        features_list.append(theta * 10000)

        if (hand_data[i] == 11 or hand_data[i] == 5):
            labels_list.append(0)
        elif (hand_data[i] == 10 or hand_data[i] == 4):
            labels_list.append(1)
        else:
            print("ERROR")

    return np.array(features_list), np.array(labels_list)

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

def parameters(model, data, hand_data):
    Delta = [0.01, 0.025, 0.05, 0.075, 0.1]
    Gamma = [0.001, 0.0025, 0.005, 0.0075, 0.01]
    Window_length = [7, 9, 11, 13]

    best_accuracy = 0
    best_params = None

    for delta in Delta:
        for gamma in Gamma:
            for window_length in Window_length:
                X, y = dataset(data, hand_data, delta, gamma, window_length)
                accuracy_val = validate(model, X, y)

                if accuracy_val > best_accuracy:
                    best_accuracy = accuracy_val
                    best_params = {
                        'delta': delta,
                        'gamma': gamma,
                        'window_length': window_length
                    }

    return best_params['delta'], best_params['gamma'], best_params['window_length']

def result(model, file_path):
    Percent = np.zeros(5)
    for i in range(9):
        for j in range(3):
            if (i == 0 and j == 1):
                data, hand_data = load_and_plot_gdf(file_path[i][j], left = 4, right = 5)
            else:
                data, hand_data = load_and_plot_gdf(file_path[i][j])
            delta, gamma, window_length = parameters(model, data, hand_data)
            X, y = dataset(data, hand_data, delta, gamma, window_length)
            report = test(model, X, y)
            Percent += report
            print(file_path[i][j], ", Report = ", report, "Parameters = ", delta, gamma, window_length)
    Percent = Percent / 27
    print(Percent)

base_path = r"C:\Users\Eyler\BCICIV_2b_gdf"

file_path = [[None] * 3 for _ in range(9)]

for i in range(9):
    for j in range(3):
        filename = f"B{i+1:02d}{j+1:02d}T.gdf"
        file_path[i][j] = os.path.join(base_path, filename)



result(NearestCentroid(), file_path)
result(LogisticRegression(random_state=42, max_iter=1000, class_weight='balanced'), file_path)
result(XGBClassifier(n_estimators=10, max_depth=6, learning_rate=0.1, random_state=42, eval_metric='logloss'), file_path)
result(RandomForestClassifier(n_estimators=10, random_state=42, class_weight='balanced', max_depth=6), file_path)
result(SVC(kernel='rbf', C=1.0, gamma='scale', class_weight='balanced', random_state=42, probability=True), file_path)
result(KNeighborsClassifier(n_neighbors=10, weights='distance', metric='euclidean'), file_path)