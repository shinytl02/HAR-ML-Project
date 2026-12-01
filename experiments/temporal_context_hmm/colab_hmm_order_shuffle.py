# ===== 셀 1: 데이터 준비 =====
import os, zipfile, time, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore'); os.environ['PYTHONWARNINGS'] = 'ignore'   # 병렬 작업 경고도 숨김
DATA = '/content/WISDM_Processed_AllSensors'
if not os.path.exists(DATA):
    from google.colab import files
    up = files.upload()                                   # WISDM_Processed_AllSensors.zip 선택
    zipfile.ZipFile(list(up)[0]).extractall('/content')

X = {k: pd.read_csv(f'{DATA}/X_{k}.csv') for k in ('train', 'val', 'test')}
y = {k: pd.read_csv(f'{DATA}/y_{k}.csv').iloc[:, 0].values for k in ('train', 'val', 'test')}
s = {k: pd.read_csv(f'{DATA}/subject_{k}.csv').iloc[:, 0].values for k in ('train', 'val', 'test')}
X_tv = pd.concat([X['train'], X['val']], ignore_index=True)
y_tv = np.concatenate([y['train'], y['val']])
s_tv = np.concatenate([s['train'], s['val']])
X_te = X['test'].reset_index(drop=True); y_te = y['test']; s_te = s['test']
print(X_tv.shape, X_te.shape)


# ===== 셀 2: 함수 =====
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import f1_score, accuracy_score
from joblib import Parallel, delayed

EAT = {'Eating Soup', 'Eating Chips', 'Eating Pasta', 'Eating Sandwich', 'Drinking'}
def labels(yk, mode):
    return yk if mode == 18 else np.array(['Eating/Drinking' if c in EAT else c for c in yk])

def shuffle_blocks(yk, sk, seed):
    """참가자마다 행동 블록 순서를 무작위로 섞음 (행동 순서 암기 방지)"""
    rng = np.random.default_rng(seed); idx = []
    for subj in pd.unique(sk):
        ii = np.where(sk == subj)[0]; ys = yk[ii]
        st = [0] + [i for i in range(1, len(ii)) if ys[i] != ys[i - 1]] + [len(ii)]
        blocks = [ii[st[b]:st[b + 1]] for b in range(len(st) - 1)]
        for b in rng.permutation(len(blocks)): idx.extend(blocks[b])
    return np.array(idx)

def add_context(Xk, sk, w):
    """같은 참가자 안에서 앞뒤 w개 윈도우의 평균·표준편차 추가 (라벨 사용 안 함)"""
    Xk = Xk.reset_index(drop=True)
    if w == 1: return Xk
    parts = []
    for subj in pd.unique(sk):
        d = Xk[sk == subj]; r = d.rolling(w, center=True, min_periods=1)
        parts.append(pd.concat([d, r.mean().add_prefix(f'm{w}_'), r.std().fillna(0).add_prefix(f's{w}_')], axis=1))
    return pd.concat(parts).loc[Xk.index]

def viterbi(P, ps):
    """HMM 스무딩: 유지 확률 ps, 다른 행동으로 바뀔 확률은 모두 동일 (순서 학습 불가)"""
    n, K = P.shape; lp = np.log(P + 1e-6)
    A = np.full((K, K), np.log((1 - ps) / (K - 1))); np.fill_diagonal(A, np.log(ps))
    d = lp[0] - np.log(K); bp = np.zeros((n, K), int)
    for t in range(1, n):
        sc = d[:, None] + A; bp[t] = sc.argmax(0); d = sc.max(0) + lp[t]
    path = np.zeros(n, int); path[-1] = d.argmax()
    for t in range(n - 1, 0, -1): path[t - 1] = bp[t, path[t]]
    return path

def smooth(P, subj, ps):
    out = np.zeros(len(P), int)
    for sj in pd.unique(subj):
        ii = np.where(subj == sj)[0]; out[ii] = viterbi(P[ii], ps)
    return out

def make_model(name, k, final=False):
    imp = SimpleImputer(strategy='median')
    if name == 'LR':
        return make_pipeline(imp, StandardScaler(), SelectKBest(f_classif, k=k), LogisticRegression(C=1, max_iter=3000))
    if name == 'SVM':
        return make_pipeline(imp, StandardScaler(), SelectKBest(f_classif, k=k),
                             SVC(C=10, gamma='scale', probability=True, random_state=42))
    return make_pipeline(imp, RandomForestClassifier(n_estimators=500 if final else 300, max_features='log2',
                                                     n_jobs=-1 if final else 1, random_state=42))

GRID = {'LR':  [(w, k) for w in (5, 9) for k in (250, 500)],
        'SVM': [(w, k) for w in (5, 9) for k in (250, 500)],
        'RF':  [(w, 'all') for w in (5, 9)]}
PS_LIST = [0.3, 0.5, 0.7, 0.9]


# ===== 셀 3: 실험 함수 =====
def prepare(mode, seed):
    itv = shuffle_blocks(y_tv, s_tv, seed); ite = shuffle_blocks(y_te, s_te, seed + 100)
    Ytv = labels(y_tv, mode)[itv]; Yte = labels(y_te, mode)[ite]
    Xtv = X_tv.iloc[itv].reset_index(drop=True); Xte = X_te.iloc[ite].reset_index(drop=True)
    return Xtv, Ytv, s_tv[itv], Xte, Yte, s_te[ite]

def run(name, mode, seeds=(1, 2, 3)):
    """seed 1에서 교차검증으로 (w, k, ps) 선택 → 모든 seed에서 Test 1번씩 평가"""
    t0 = time.time()
    Xtv, Ytv, stv, Xte, Yte, ste = prepare(mode, seeds[0])
    XC = {w: add_context(Xtv, stv, w) for w in {w for w, _ in GRID[name]}}
    folds = list(GroupKFold(5).split(Xtv, Ytv, stv))
    def fold(w, k, f):
        tr, va = folds[f]; m = make_model(name, k).fit(XC[w].iloc[tr], Ytv[tr])
        return w, k, f, va, m.predict_proba(XC[w].iloc[va]), m.classes_
    res = Parallel(n_jobs=-1)(delayed(fold)(w, k, f) for (w, k) in GRID[name] for f in range(5))
    cv = []
    for (w, k) in GRID[name]:
        P = np.zeros((len(Ytv), len(res[0][5])))
        for (ww, kk, f, va, pr, cls) in res:
            if (ww, kk) == (w, k): P[va] = pr
        raw = f1_score(Ytv, cls[P.argmax(1)], average='macro')
        for ps in PS_LIST:
            cv.append(dict(w=w, k=k, ps=ps, cv_raw=raw, cv_hmm=f1_score(Ytv, cls[smooth(P, stv, ps)], average='macro')))
    cv = pd.DataFrame(cv); best = cv.sort_values('cv_hmm', ascending=False).iloc[0]
    w, ps = int(best.w), float(best.ps)
    k = 'all' if str(best.k) == 'all' else int(float(best.k))
    print(f'[{name} {mode}개] CV 선택: w={w}, k={k}, ps={ps} | CV raw {best.cv_raw:.4f} → HMM {best.cv_hmm:.4f}')
    rows = []
    for seed in seeds:
        Xtv, Ytv, stv, Xte, Yte, ste = prepare(mode, seed)
        Xtr_w, Xte_w = add_context(Xtv, stv, w), add_context(Xte, ste, w)
        m = make_model(name, k, final=True).fit(Xtr_w, Ytv)
        P = m.predict_proba(Xte_w); cls = m.classes_
        p_raw, p_hmm = cls[P.argmax(1)], cls[smooth(P, ste, ps)]
        rows.append(dict(model=name, classes=mode, seed=seed, w=w, k=k, ps=ps,
                         test_f1_ctx=f1_score(Yte, p_raw, average='macro'),
                         test_f1_hmm=f1_score(Yte, p_hmm, average='macro'),
                         test_acc_hmm=accuracy_score(Yte, p_hmm)))
        print(f'   seed {seed}: 맥락 {rows[-1]["test_f1_ctx"]:.4f} → HMM {rows[-1]["test_f1_hmm"]:.4f} (acc {rows[-1]["test_acc_hmm"]:.4f})')
    print(f'   소요 {time.time() - t0:.0f}초')
    return rows


# ===== 셀 4: 실행 (LR → SVM → RF, 18개/14개) =====
OUT = '/content/HMM_results'; os.makedirs(OUT, exist_ok=True)
ALL = []
for name in ['LR', 'SVM', 'RF']:
    for mode in [18, 14]:
        ALL += run(name, mode)
        pd.DataFrame(ALL).to_csv(f'{OUT}/hmm_all_seeds.csv', index=False)   # 중간 저장

df = pd.DataFrame(ALL)
summary = df.groupby(['model', 'classes']).agg(
    ctx_mean=('test_f1_ctx', 'mean'), hmm_mean=('test_f1_hmm', 'mean'),
    hmm_std=('test_f1_hmm', 'std'), acc_mean=('test_acc_hmm', 'mean')).round(4)
summary.to_csv(f'{OUT}/hmm_summary.csv')
display(summary)


# ===== 셀 5: 결과 다운로드 =====
import shutil
from google.colab import files
shutil.make_archive(OUT, 'zip', OUT); files.download(f'{OUT}.zip')


# ===== 셀 6: 15개 행동 (먹기 4개만 통합, 마시기 따로) — 셀 1~3 실행 후 =====
EAT4 = {'Eating Soup', 'Eating Chips', 'Eating Pasta', 'Eating Sandwich'}
def labels(yk, mode):
    if mode == 18: return yk
    grp = EAT4 if mode == 15 else EAT
    return np.array(['Eating' if mode == 15 and c in grp else
                     'Eating/Drinking' if c in grp else c for c in yk])

ALL15 = []
for name in ['LR', 'SVM', 'RF']:
    ALL15 += run(name, 15)
    pd.DataFrame(ALL15).to_csv(f'{OUT}/hmm_15class_seeds.csv', index=False)
df15 = pd.DataFrame(ALL15)
summary15 = df15.groupby(['model', 'classes']).agg(
    ctx_mean=('test_f1_ctx', 'mean'), hmm_mean=('test_f1_hmm', 'mean'),
    hmm_std=('test_f1_hmm', 'std'), acc_mean=('test_acc_hmm', 'mean')).round(4)
summary15.to_csv(f'{OUT}/hmm_15class_summary.csv')
display(summary15)
