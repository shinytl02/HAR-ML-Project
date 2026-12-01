# ===== 셀 7: 실험 2 보완 — 학습 데이터 양 × 특징 선택 (364개 특징, 세 모델) =====
# 셀 1~2가 실행된 상태에서 실행 (X_tv, y_tv, s_tv, X_te, y_te 사용)
from sklearn.model_selection import GroupKFold
OUT = '/content/HMM_results'; os.makedirs(OUT, exist_ok=True)
FRACS  = [0.25, 0.5, 1.0]          # 학습 참가자 비율 (42명 기준 → 10명 / 21명 / 42명)
SEEDS  = [1, 2, 3]
K_LIST = [50, 100, 150, 250]       # 특징 선택 후보 (학습 데이터 안에서 교차검증으로 선택)

def make_m(name, k):
    sel = [] if k == 'all' else [SelectKBest(f_classif, k=k)]
    imp = SimpleImputer(strategy='median')
    if name == 'LR':
        return make_pipeline(imp, StandardScaler(), *sel, LogisticRegression(C=1, max_iter=3000))
    if name == 'SVM':
        return make_pipeline(imp, StandardScaler(), *sel, SVC(C=30, gamma=0.001, random_state=42))
    return make_pipeline(imp, *sel, RandomForestClassifier(n_estimators=300, max_features='log2', n_jobs=1, random_state=42))

def one_run(name, frac, seed):
    rng = np.random.default_rng(seed)
    subs = pd.unique(s_tv)
    pick = subs if frac == 1.0 else rng.choice(subs, int(round(len(subs) * frac)), replace=False)
    m_ = np.isin(s_tv, pick); Xs, ys, ss = X_tv[m_].reset_index(drop=True), y_tv[m_], s_tv[m_]
    # k 선택: 뽑힌 참가자 안에서만 3-fold 교차검증 (Test 사용 안 함)
    folds = list(GroupKFold(3).split(Xs, ys, ss))
    cvk = {k: np.mean([f1_score(ys[va], make_m(name, k).fit(Xs.iloc[tr], ys[tr]).predict(Xs.iloc[va]), average='macro')
                       for tr, va in folds]) for k in K_LIST}
    best_k = max(cvk, key=cvk.get)
    out = []
    for cond, k in [('전체 364개', 'all'), ('특징 선택', best_k)]:
        m = make_m(name, k)
        t = time.perf_counter(); m.fit(Xs, ys); tr_s = time.perf_counter() - t
        t = time.perf_counter(); p = m.predict(X_te); pr_ms = (time.perf_counter() - t) / len(X_te) * 1000
        out.append(dict(model=name, frac=f'{int(frac*100)}%', n_subj=len(pick), seed=seed, condition=cond, k=k,
                        test_f1=f1_score(y_te, p, average='macro'), test_acc=accuracy_score(y_te, p),
                        train_s=tr_s, pred_ms=pr_ms))
    return out

t0 = time.time()
jobs = [(n, f, sd) for n in ['LR', 'SVM', 'RF'] for f in FRACS for sd in (SEEDS if f < 1.0 else SEEDS[:1])]   # 100%는 참가자가 같아 1회
res = Parallel(n_jobs=-1, verbose=5)(delayed(one_run)(*j) for j in jobs)
E2 = pd.DataFrame([r for rr in res for r in rr])
E2.to_csv(f'{OUT}/exp2_v2_raw.csv', index=False)
print(f'소요 {time.time() - t0:.0f}초')

# 요약: 조건별 평균 ± 표준편차, 특징 선택 효과(Δ)
summ = E2.groupby(['model', 'frac', 'condition']).agg(f1=('test_f1', 'mean'), f1_std=('test_f1', 'std'),
                                                      train_s=('train_s', 'mean'), pred_ms=('pred_ms', 'mean')).round(4)
display(summ)
piv = E2.pivot_table(index=['model', 'frac', 'seed'], columns='condition', values='test_f1')
piv['delta'] = piv['특징 선택'] - piv['전체 364개']
delta = piv.groupby(['model', 'frac']).delta.agg(['mean', 'std', lambda d: int((d > 0).sum())]).round(4)
delta.columns = ['Δ평균 (선택−전체)', 'Δ표준편차', '선택이 더 좋은 seed 수']
display(delta)
print(E2.groupby(['model', 'frac']).k.agg(lambda v: sorted(set(x for x in v if x != 'all'))))   # 선택된 k
summ.to_csv(f'{OUT}/exp2_v2_summary.csv'); delta.to_csv(f'{OUT}/exp2_v2_delta.csv')
