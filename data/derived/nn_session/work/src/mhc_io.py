"""Shared input code: compact minute-level cache (uint8) of the raw float32 arrays.

The raw array (n_days, 19, 1440) float32 is re-coded, minute by minute and without any temporal
downsampling, into (n_days, 9, 1440) uint8 plus a (n_days, 19) bool table of "channel is NaN for the whole day"
(in the data a channel is either NaN for the whole day or has no NaN at all; minute-level NaN that might occur in
another split are treated as 0 / HR missing, and the day flag is set only if the whole day is NaN).

codes (c = stored uint8):
  0 iphone_steps      c = round(16*sqrt(x))        x = (c/16)^2     steps/min
  1 iphone_distance   c = round(11*sqrt(x))        x = (c/11)^2     m/min
  2 iphone_flights    c = round(90*sqrt(x))        x = (c/90)^2
  3 watch_steps       as 0
  4 watch_distance    as 1
  5 watch_hr          c = 0 if x<=0 or NaN (missing) else clip(round((60x-25)*1.25)+1, 1, 255); bpm = (c-1)/1.25+25
  6 watch_energy      c = round(2*sqrt(x))         x = (c/2)^2      cal/min
  7 bits: asleep(1) inbed(2) workout channels 9..14 (4,8,16,32,64,128)
  8 bits: workout channels 15..18 (1,2,4,8)
"""
import numpy as np

N_CH, N_MIN, N_Q = 19, 1440, 9
SQRT_SCALE = {0: 16.0, 1: 11.0, 2: 90.0, 3: 16.0, 4: 11.0, 6: 2.0}


def quantise(x):
    """x: float32 (n, 19, 1440) -> (uint8 (n, 9, 1440), bool (n, 19))."""
    n = x.shape[0]
    nan = np.isnan(x)
    dayflag = nan.all(axis=2)
    out = np.zeros((n, N_Q, N_MIN), np.uint8)
    for c, s in SQRT_SCALE.items():
        v = np.nan_to_num(x[:, c], nan=0.0, posinf=0.0, neginf=0.0)
        np.maximum(v, 0, out=v)
        out[:, c] = np.clip(np.rint(np.sqrt(v) * s), 0, 255).astype(np.uint8)
    hr = np.nan_to_num(x[:, 5], nan=0.0, posinf=0.0, neginf=0.0)
    code = np.clip(np.rint((hr * 60.0 - 25.0) * 1.25) + 1, 1, 255)
    out[:, 5] = np.where(hr > 0, code, 0).astype(np.uint8)
    b = (np.nan_to_num(x[:, 7:19], nan=0.0) > 0.5)
    w7 = np.array([1, 2, 4, 8, 16, 32, 64, 128], np.uint8)
    out[:, 7] = (b[:, 0:8] * w7[None, :, None]).sum(1).astype(np.uint8)
    out[:, 8] = (b[:, 8:12] * w7[None, :4, None]).sum(1).astype(np.uint8)
    return out, dayflag


def open_raw(data_dir, n_days):
    return np.memmap(f"{data_dir}/minutes.f32", dtype="<f4", mode="r", shape=(n_days, N_CH, N_MIN))
