import serial
import numpy as np
import joblib
import time
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from features import extract_features

# settings
PORT = "COM5"
BAUD = 9600

WINDOW = 10
RECORD_SECONDS = 6
GESTURES = ["Open", "Close"]

# start serial
ser = serial.Serial(PORT, BAUD)
time.sleep(2)

X = []
y = []

print("=== LIVE SUBJECT CALIBRATION (Open vs Close) ===")

# record data
for gesture in GESTURES:
    input(f"\nPerform {gesture}. Press Enter...")
    print(f"Recording {gesture} for {RECORD_SECONDS} seconds...")

    start_time = time.time()
    raw_buffer = []

    while time.time() - start_time < RECORD_SECONDS:
        try:
            line = ser.readline().decode().strip()
            parts = line.split(",")

            if len(parts) < 4:
                continue

            s1, s2, s3, s4 = map(int, parts[:4])

            if 0 in [s1, s2, s3, s4]:
                continue

            raw_buffer.append([s1, s2, s3, s4])

        except:
            continue

    raw_buffer = np.array(raw_buffer)

    for i in range(0, len(raw_buffer) - WINDOW, WINDOW):
        window = raw_buffer[i:i+WINDOW]
        features = extract_features(window)

        X.append(features)
        y.append(gesture)

    print(f"{gesture} data collected.")

# train model
print("\nTraining subject-specific model...")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

model = RandomForestClassifier(
    n_estimators=500,
    max_depth=20,
    class_weight='balanced',
    random_state=42
)

model.fit(X_scaled, y_encoded)

# save model
joblib.dump(model, "subject_model.pkl")
joblib.dump(scaler, "subject_scaler.pkl")
joblib.dump(label_encoder, "subject_encoder.pkl")

print("Model saved.")
