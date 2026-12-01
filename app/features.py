"""
앱(JavaScript)과 학습(Python)에서 '완전히 똑같이' 계산할 특징 정의.
입력: 20Hz로 리샘플된 가속도(ax,ay,az; m/s^2, 중력 포함), 자이로(gx,gy,gz; rad/s) 한 윈도우
- 폰 부호 규약(안드로이드/아이폰)에 영향받지 않도록 크기·절댓값·중력 투영 위주로 구성
- 앉기/서기 구분용으로 '중력이 폰의 어느 축에 걸리는지'(절댓값 비율)를 사용 → 세로로 주머니에 넣는다고 가정
"""
import numpy as np

FS = 20.0
BANDS = [(0.5, 1.5), (1.5, 2.5), (2.5, 3.5), (3.5, 5.0), (5.0, 8.0)]


def _stats(x, prefix):
    q = np.percentile(x, [10, 25, 50, 75, 90])
    return {
        f'{prefix}_mean': x.mean(), f'{prefix}_std': x.std(),
        f'{prefix}_min': x.min(), f'{prefix}_max': x.max(),
        f'{prefix}_p10': q[0], f'{prefix}_p25': q[1], f'{prefix}_p50': q[2],
        f'{prefix}_p75': q[3], f'{prefix}_p90': q[4],
        f'{prefix}_mad': np.mean(np.abs(np.diff(x))),          # 평균 변화량 (jerk 근사)
    }


def _spectral(x, prefix):
    x = x - x.mean()
    n = len(x)
    spec = np.abs(np.fft.rfft(x)) ** 2 / n
    freqs = np.fft.rfftfreq(n, d=1.0 / FS)
    total = spec[1:].sum() + 1e-9
    out = {}
    for lo, hi in BANDS:
        m = (freqs >= lo) & (freqs < hi)
        out[f'{prefix}_band_{lo}_{hi}'] = spec[m].sum() / total     # 대역별 에너지 비율
    k = 1 + int(np.argmax(spec[1:]))
    out[f'{prefix}_domfreq'] = freqs[k]                            # 주 주파수 (걸음 리듬)
    out[f'{prefix}_energy'] = total / n
    return out


def window_features(acc, gyr):
    """acc, gyr: (N,3) numpy arrays at 20Hz"""
    f = {}
    g = acc.mean(axis=0)
    gn = np.linalg.norm(g) + 1e-9
    gu = g / gn
    amag = np.linalg.norm(acc, axis=1)
    vert = acc @ gu                                  # 중력 방향(수직) 성분
    horiz = np.linalg.norm(acc - np.outer(vert, gu), axis=1)
    gmag = np.linalg.norm(gyr, axis=1)

    f.update(_stats(amag, 'amag'))
    f.update(_stats(vert - gn, 'avert'))
    f.update(_stats(horiz, 'ahoriz'))
    f.update(_stats(gmag, 'gmag'))
    f.update(_spectral(amag, 'amag'))
    f.update(_spectral(vert, 'avert'))
    f.update(_spectral(gmag, 'gmag'))
    # 자세: 중력이 폰 각 축에 걸리는 비율 (부호 무시)
    f['grav_x'] = abs(g[0]) / gn
    f['grav_y'] = abs(g[1]) / gn
    f['grav_z'] = abs(g[2]) / gn
    f['grav_norm'] = gn
    # 축 간 상관 (부호 무시)
    a = acc - acc.mean(axis=0)
    sd = a.std(axis=0) + 1e-9
    c = (a.T @ a) / len(a) / np.outer(sd, sd)
    f['corr_xy'] = abs(c[0, 1]); f['corr_xz'] = abs(c[0, 2]); f['corr_yz'] = abs(c[1, 2])
    return f
