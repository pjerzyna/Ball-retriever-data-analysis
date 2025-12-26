import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

wheel_base_my_robot = 0.16

# sprawdzenie jaki mam krok, pomiedzy kolejnymi danymi
def mean_and_median_dt(csv_path: str):
    df = pd.read_csv(csv_path)
    dt = df["t_ms"].diff().dropna()

    mean_dt = dt.mean()
    median_dt = dt.median()

    return mean_dt, median_dt

#wykres yaw(t)
def plot_yaw(csv_path: str):
    df = pd.read_csv(csv_path)

    df = df.dropna(subset=["t_ms", "gz_dps"]).sort_values("t_ms").reset_index(drop=True)

    # dt w sekundach
    dt = df["t_ms"].diff() / 1000.0

    # gz w rad/s
    gz_rad_s = np.deg2rad(df["gz_dps"])

    # yaw(t) = integral(gz * dt)
    yaw_rad = (gz_rad_s * dt).fillna(0).cumsum()
    yaw_deg = np.rad2deg(yaw_rad)

    # wykres
    plt.figure()
    plt.plot(df["t_ms"] / 1000.0, yaw_deg)   # oś czasu w sekundach
    plt.xlabel("t [s]")
    plt.ylabel("yaw [deg]")
    plt.title("Yaw(t) z całkowania gz_dps")
    plt.grid(True)
    plt.show()

# rekonstrukcja trajektorii 2D (x, y) z enkoderow
def plot_trajectory(csv_path: str, wheel_base_m: float, use_gyro_yaw: bool = False):
    """
    Odtwarza trajektorię robota (x,y) z danych vL, vR (odometria różnicowa).
    Jeśli use_gyro_yaw=True i jest kolumna gz_dps, to yaw liczony z żyroskopu,
    a prędkość liniowa z enkoderów.
    """
    df = pd.read_csv(csv_path).copy()
    need_cols = {"t_ms", "vL", "vR"}
    if not need_cols.issubset(df.columns):
        raise ValueError(f"CSV musi mieć kolumny {need_cols}, a ma: {set(df.columns)}")

    df = df.dropna(subset=["t_ms", "vL", "vR"]).sort_values("t_ms").reset_index(drop=True)

    t = df["t_ms"].to_numpy() / 1000.0
    dt = np.diff(t, prepend=t[0])
    dt[0] = 0.0

    vL = df["vL"].to_numpy()
    vR = df["vR"].to_numpy()

    # prędkość liniowa i kątowa z enkoderów
    v = 0.5 * (vR + vL)
    omega_enc = (vR - vL) / wheel_base_m  # rad/s

    # yaw: albo z enkoderów, albo z żyroskopu
    if use_gyro_yaw:
        if "gz_dps" not in df.columns:
            raise ValueError("use_gyro_yaw=True, ale w CSV nie ma kolumny gz_dps")
        omega_gyro = np.deg2rad(df["gz_dps"].to_numpy())
        yaw = np.cumsum(omega_gyro * dt)
    else:
        yaw = np.cumsum(omega_enc * dt)

    # integracja pozycji
    x = np.cumsum(v * np.cos(yaw) * dt)
    y = np.cumsum(v * np.sin(yaw) * dt)

    # wykres trajektorii
    plt.figure()
    plt.plot(x, y)
    plt.scatter([x[0]], [y[0]], marker="o", label="start")
    plt.scatter([x[-1]], [y[-1]], marker="x", label="stop")
    plt.axis("equal")
    plt.xlabel("x [m]")
    plt.ylabel("y [m]")
    plt.title("Trajektoria robota (odometria)")
    plt.grid(True)
    plt.legend()
    plt.show()

# trajektoria 2d z fuzji imu+enkodery
def plot_trajectory_fused(
    csv_path: str,
    wheel_base_m: float,
    alpha: float = 0.98,
    calibrate_bias_from_first_s: float = 1.0, #higiena danych
    drop_imu_outliers: bool = True
):
    """
    Rekonstrukcja trasy (x,y) z enkoderów + IMU.
    - v z enkoderów
    - yaw-rate omega z żyra, korygowana omega z enkoderów (komplementarnie)
    alpha blisko 1 => bardziej ufamy gyro (szybkie, mniej szumu), ale dryf koryguje enkoder.
    """

    df = pd.read_csv(csv_path).copy()
    need = {"t_ms", "vL", "vR", "gz_dps"}
    if not need.issubset(df.columns):
        raise ValueError(f"CSV musi mieć kolumny {need}, a ma: {set(df.columns)}")

    df = df.dropna(subset=list(need)).sort_values("t_ms").reset_index(drop=True)

    # czas
    t = df["t_ms"].to_numpy(dtype=float) / 1000.0
    dt = np.diff(t, prepend=t[0])
    dt[0] = 0.0

    vL = df["vL"].to_numpy(dtype=float)
    vR = df["vR"].to_numpy(dtype=float)

    # v z enkoderów
    v = 0.5 * (vL + vR)

    # omega z enkoderów
    omega_enc = (vR - vL) / wheel_base_m  # rad/s

    # omega z żyra
    omega_gyro = np.deg2rad(df["gz_dps"].to_numpy(dtype=float))  # rad/s

    # opcjonalnie: wywal absurdalne outliery IMU (np. te Twoje "6.7g, 93 dps")
    if drop_imu_outliers:
        # sensowny limit dla TT-robotka: np. 500 dps to już kosmos; ustawiamy dość wysoko
        omega_gyro = np.clip(omega_gyro, -np.deg2rad(500), np.deg2rad(500))

    # kalibracja biasu żyra z pierwszych N sekund (zakłada: na starcie raczej stoi)
    if calibrate_bias_from_first_s and calibrate_bias_from_first_s > 0:
        mask = (t - t[0]) <= calibrate_bias_from_first_s
        if mask.sum() >= 5:
            gyro_bias = np.mean(omega_gyro[mask])
            omega_gyro = omega_gyro - gyro_bias

    # Komplementarna fuzja omega: filtr na omega, nie na yaw
    omega_fused = alpha * omega_gyro + (1.0 - alpha) * omega_enc

    # Integracja yaw i pozycji
    yaw = np.cumsum(omega_fused * dt)

    x = np.cumsum(v * np.cos(yaw) * dt)
    y = np.cumsum(v * np.sin(yaw) * dt)

    # --- wykresy ---
    plt.figure()
    plt.plot(x, y)
    plt.scatter([x[0]], [y[0]], marker="o", label="start")
    plt.scatter([x[-1]], [y[-1]], marker="x", label="stop")
    plt.axis("equal")
    plt.xlabel("x [m]")
    plt.ylabel("y [m]")
    plt.title(f"Trajektoria (fuzja IMU+enkodery), alpha={alpha}")
    plt.grid(True)
    plt.legend()
    plt.show()

    # (opcjonalnie) szybki wykres porównawczy omega
    plt.figure()
    plt.plot(t, omega_gyro, label="omega_gyro [rad/s]")
    plt.plot(t, omega_enc,  label="omega_enc  [rad/s]")
    plt.plot(t, omega_fused,label="omega_fused[rad/s]")
    plt.xlabel("t [s]")
    plt.ylabel("omega [rad/s]")
    plt.title("Porównanie prędkości kątowej")
    plt.grid(True)
    plt.legend()
    plt.show()

def sum_pulses(path: str, col: str = "pR") -> int:
    """
    Z pliku CSV wyciąga kolumnę pR (domyślnie) i sumuje jako int.
    """

    df = pd.read_csv(path)

    if col not in df.columns:
        raise ValueError(f"Brak kolumny '{col}'. Dostępne: {list(df.columns)}")

    s = pd.to_numeric(df[col], errors="coerce")
    total = int(s.fillna(0).sum())

    print(f"Plik: {path}")
    print(f"Suma {col}: {total}")
    print(f"Wiersze: {len(df)}, NaN w {col}: {s.isna().sum()}")

    # bonus: porównaj z pL jeśli istnieje
    if "pL" in df.columns:
        sL = pd.to_numeric(df["pL"], errors="coerce")
        totalL = int(sL.fillna(0).sum())
        print(f"Suma pL: {totalL}")

    return total



plot_trajectory_fused("logi_inzynierka/jazda_prosto_najlepsza/log_jazda_prosto2.csv", wheel_base_m=wheel_base_my_robot, alpha=0.9)
