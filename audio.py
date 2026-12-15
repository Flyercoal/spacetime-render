"""Synthesized score + sound design for CURVATURE v2 (61 s). Writes audio.wav."""
import numpy as np, wave
import sim

SR, DUR = 44100, sim.DUR
N = int(SR * DUR)
t = np.arange(N) / SR
rng = np.random.default_rng(3)


def ss(a, b, x):
    k = np.clip((x - a) / (b - a), 0, 1); return k * k * (3 - 2 * k)


def env(t0, att, dec):
    e = np.zeros(N); i0 = int(t0 * SR)
    if i0 >= N: return e
    tt = t[i0:] - t0
    e[i0:] = np.minimum(1, tt / att) * np.exp(-np.maximum(tt - att, 0) / dec)
    return e


def lowpass(x, fc):
    X = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1 / SR)
    return np.fft.irfft(X / (1 + (f / fc) ** 4), len(x))


def bandsweep(src, f0, f1, t0, t1):
    out = np.zeros(N); blk = 2048
    for s in range(int(t0 * SR), min(N - blk, int(t1 * SR)), blk // 2):
        k = (s / SR - t0) / (t1 - t0); fc = f0 * (f1 / f0) ** k
        X = np.fft.rfft(src[s:s + blk] * np.hanning(blk)); f = np.fft.rfftfreq(blk, 1 / SR)
        X *= np.exp(-((np.log(f + 1) - np.log(fc)) / 0.35) ** 2)
        out[s:s + blk] += np.fft.irfft(X, blk)
    return out


def pad(freqs):
    x = np.zeros(N)
    for i, f in enumerate(freqs):
        for d in (-0.6, 0.0, 0.7):
            ph = rng.uniform(0, 6.28)
            lfo = 0.65 + 0.35 * np.sin(2 * np.pi * (0.06 + 0.03 * i) * t + ph)
            x += lfo * (np.sin(2 * np.pi * (f + d) * t + ph) + 0.18 * np.sin(4 * np.pi * (f + d) * t))
    return x / (len(freqs) * 3)


def boom(t0, amp, f0=95, f1=32, dec=2.2):
    tt = np.maximum(t - t0, 0); f = f1 + (f0 - f1) * np.exp(-tt * 3)
    return amp * np.sin(2 * np.pi * np.cumsum(f) / SR) * env(t0, 0.005, dec)


def bell(t0, f, amp, dec=1.0):
    return amp * (np.sin(2 * np.pi * f * t) + 0.3 * np.sin(2 * np.pi * 2.76 * f * t)) * env(t0, 0.004, dec)


cA = pad([110, 164.81, 220, 246.94, 329.63])
cB = pad([87.31, 130.81, 220, 261.63, 329.63])
cC = pad([73.42, 110, 174.61, 220, 293.66])
wB = ss(30.5, 33.5, t); wC = ss(45.5, 48.0, t)
music = (cA * (1 - wB) + cB * wB * (1 - wC) + cC * wC) * (0.55 + 0.45 * ss(0, 3, t))
music *= 1 + 0.35 * ss(22, 25, t) * (1 - ss(29, 31, t))

noise = rng.normal(0, 1, N)
sfx = np.zeros(N)
for t0 in (0.6, 2.8):                                    # protostar ripples
    sfx += boom(t0, 0.25, 70, 40, 0.8)
sfx += 0.45 * bandsweep(noise, 300, 2600, 3.6, 5.5) * ss(3.6, 5.3, t) * (1 - ss(5.4, 5.55, t))
sfx += boom(5.5, 0.95)
sfx += 0.35 * lowpass(noise, 1800) * env(5.5, 0.003, 0.35)
for f in (1318.5, 1760, 2637, 3520):
    sfx += 0.05 * np.sin(2 * np.pi * f * t) * env(5.55, 0.02, 1.6)
sfx += 0.2 * bandsweep(noise, 900, 400, 9.2, 11.5) * ss(9.2, 10, t) * (1 - ss(10.5, 11.5, t))
notes = [659.25, 739.99, 880, 987.77, 1108.7, 1318.5, 1479.98, 1760]
for i, p in enumerate(sorted(sim.PL, key=lambda p: p[6])):
    sfx += bell(p[6] + 1.5, notes[i % len(notes)], 0.11, 0.9)
sfx += 0.45 * bandsweep(noise, 3000, 250, 29.0, 33.0) * ss(29.0, 30.0, t) * (1 - ss(32.0, 33.0, t))
sfx += bell(33.3, 1760, 0.09, 0.5)
for k, t0 in enumerate((37.8, 38.2, 38.6, 39.0)):
    sfx += 0.05 * np.sin(2 * np.pi * (1568 + 120 * k) * t) * env(t0, 0.003, 0.35)
sfx += 0.18 * np.sin(2 * np.pi * 55 * t) * env(41.1, 1.2, 3.0)
sfx += 0.55 * bandsweep(noise, 200, 3500, 44.0, 48.0) * ss(44.0, 47.7, t) * (1 - ss(47.8, 48.0, t))
sfx += boom(48.0, 1.0, 80, 28, 3.0)
sfx += lowpass(noise, 70) * 4.0 * ss(47.5, 50, t) * (0.8 + 0.2 * np.sin(2 * np.pi * 0.3 * t))
sfx += 0.25 * np.sin(2 * np.pi * 41.2 * t) * ss(48, 50, t)
for k, t0 in enumerate((48.8, 49.2, 49.6, 50.0)):
    sfx += 0.05 * np.sin(2 * np.pi * (2093 + 180 * k) * t) * env(t0, 0.003, 0.4)
sfx += 0.4 * bandsweep(noise, 500, 4000, 53.6, 54.7) * ss(53.6, 54.6, t) * (1 - ss(54.6, 54.8, t))
sfx += 0.5 * lowpass(noise, 3000) * env(54.6, 0.01, 0.9) + boom(54.6, 0.6, 120, 40, 1.4)
sfx += boom(57.2, 0.6, 70, 36, 2.5)
for f in (440, 659.25, 880):
    sfx += 0.07 * np.sin(2 * np.pi * f * t) * env(57.25, 0.3, 2.5)

dry = music * 0.55 + sfx
ir_len = int(2.6 * SR)
ir = rng.normal(0, 1, ir_len) * np.exp(-np.arange(ir_len) / (0.55 * SR))
ir = lowpass(np.concatenate([ir, np.zeros(N - ir_len)]), 5000)[:ir_len]; ir /= np.sqrt((ir ** 2).sum())
L_ = N + ir_len
D = np.fft.rfft(dry, L_)
wetL = np.fft.irfft(D * np.fft.rfft(ir, L_), L_)[:N]
wetR = np.fft.irfft(D * np.fft.rfft(np.roll(ir, 331), L_), L_)[:N]
fade = 1 - ss(59.8, 61.0, t)
L = (dry * 0.8 + wetL * 0.45) * fade; R = (dry * 0.8 + wetR * 0.45) * fade
pk = max(np.abs(L).max(), np.abs(R).max())
L = np.tanh(1.2 * L / pk) / np.tanh(1.2) * 0.89; R = np.tanh(1.2 * R / pk) / np.tanh(1.2) * 0.89
with wave.open("audio.wav", "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    w.writeframes((np.stack([L, R], -1) * 32767).astype(np.int16).tobytes())
print("audio.wav", DUR, "s")
