import numpy as np


def extract_features(window, centered=False):
    # centered=True is what the live Open/Close models use:
    # subtract the mean first and add how much each sensor contributes
    if centered:
        window = window - np.mean(window, axis=0)

    features = []
    for ch in range(window.shape[1]):
        signal = window[:, ch]

        mean = np.mean(signal)
        std = np.std(signal)
        rms = np.sqrt(np.mean(signal**2))
        mav = np.mean(np.abs(signal))
        wl = np.sum(np.abs(np.diff(signal)))
        zc = np.sum(np.diff(np.sign(signal)) != 0)

        features.extend([mean, std, rms, mav, wl, zc])

    if centered:
        energy = np.mean(np.abs(window), axis=0)
        ratio = energy / (np.sum(energy) + 1e-8)
        features.extend(ratio)

    return features
