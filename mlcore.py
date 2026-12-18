"""ROBT 407 shared NumPy learning toolkit. Uses SciPy only where allowed.
All classification labels use {-1,+1}; scores may be arbitrary reals.
"""
from __future__ import annotations
import itertools
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve


def add_bias(X):
    X = np.asarray(X, dtype=float)
    if X.ndim == 1: X = X[:, None]
    return np.column_stack((np.ones(X.shape[0]), X))


def legendre_features(x, Q):
    x = np.asarray(x, dtype=float).reshape(-1)
    if Q < 0: raise ValueError('Q must be nonnegative')
    Z = np.empty((len(x), Q + 1), float); Z[:, 0] = 1.
    if Q >= 1: Z[:, 1] = x
    for k in range(2, Q + 1):
        Z[:, k] = ((2*k-1)*x*Z[:, k-1] - (k-1)*Z[:, k-2])/k
    return Z


def poly_features(X, Q):
    """Total-degree monomials up to Q, including constant; terms ordered by degree."""
    X = np.asarray(X, dtype=float)
    if X.ndim == 1: X = X[:, None]
    if Q < 0: raise ValueError('Q must be nonnegative')
    terms = [np.ones(len(X))]
    for degree in range(1, Q + 1):
        for ids in itertools.combinations_with_replacement(range(X.shape[1]), degree):
            terms.append(np.prod(X[:, ids], axis=1))
    return np.column_stack(terms)


def poly_feature_names(n_features, Q):
    names = ['bias']
    for degree in range(1, Q + 1):
        for ids in itertools.combinations_with_replacement(range(n_features), degree):
            names.append('*'.join(f'x{i}' for i in ids))
    return names


def tensor_legendre_features(X, Q):
    """Full tensor product of 1-D Legendre features, each degree 0..Q."""
    X = np.asarray(X, float)
    if X.ndim == 1: X = X[:, None]
    bases = [legendre_features(X[:, j], Q) for j in range(X.shape[1])]
    out = bases[0]
    for b in bases[1:]: out = (out[:, :, None] * b[:, None, :]).reshape(len(X), -1)
    return out


def standardize(X, mean=None, std=None, with_mean=True):
    """Return transformed X, fitted mean, fitted scale; reuse both on validation/test."""
    X = np.asarray(X, dtype=float)
    if mean is None: mean = X.mean(axis=0) if with_mean else np.zeros(X.shape[1])
    if std is None: std = X.std(axis=0)
    safe = np.where(np.asarray(std) < 1e-12, 1., std)
    return (X - mean) / safe, np.asarray(mean), safe


def kfold_indices(N, K, rng):
    if not 2 <= K <= N: raise ValueError('Need 2 <= K <= N')
    parts = np.array_split(rng.permutation(N), K)
    return [(np.concatenate([parts[j] for j in range(K) if j != i]), parts[i]) for i in range(K)]


def stratified_split_indices(y, test_fraction, rng):
    y = np.asarray(y); train, test = [], []
    for cls in np.unique(y):
        ids = rng.permutation(np.flatnonzero(y == cls)); n = max(1, int(round(len(ids)*test_fraction)))
        test.extend(ids[:n]); train.extend(ids[n:])
    return np.asarray(train, dtype=int), np.asarray(test, dtype=int)


def classify(scores): return np.where(np.asarray(scores) >= 0, 1, -1)
def error(y, pred): return np.mean(np.asarray(y) != np.asarray(pred))
def accuracy(y, pred): return 1. - error(y, pred)


def confusion_matrix(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    return np.array([[np.sum((y == -1) & (pred == -1)), np.sum((y == -1) & (pred == 1))],
                     [np.sum((y == 1) & (pred == -1)), np.sum((y == 1) & (pred == 1))]], dtype=int)


def precision(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return tp/(tp+fp) if tp+fp else 0.


def recall(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return tp/(tp+fn) if tp+fn else 0.


def f1(y, pred):
    p, r = precision(y, pred), recall(y, pred)
    return 2*p*r/(p+r) if p+r else 0.


def roc_curve(y, scores):
    """Return FPR, TPR, thresholds, including initial (0,0); +1 is positive."""
    y = np.asarray(y); scores = np.asarray(scores)
    order = np.argsort(-scores, kind='mergesort')
    ys, ss = (y[order] == 1).astype(int), scores[order]
    ends = np.r_[np.flatnonzero(np.diff(ss)), len(ss)-1]
    tp = np.cumsum(ys)[ends]; fp = 1+ends-tp
    P, N = np.sum(ys), len(ys)-np.sum(ys)
    tpr = np.r_[0, tp/max(P,1)]; fpr = np.r_[0, fp/max(N,1)]
    return fpr, tpr, np.r_[np.inf, ss[ends]]


def auc(y, scores):
    fpr, tpr, _ = roc_curve(y, scores)
    return float(np.trapezoid(tpr, fpr)) if hasattr(np, 'trapezoid') else float(np.trapz(tpr, fpr))


def mse(y, pred): return float(np.mean((np.asarray(y)-np.asarray(pred))**2))
def r2(y, pred):
    y = np.asarray(y); return 1. - np.sum((y-pred)**2)/np.sum((y-y.mean())**2)


def gradient_check(f, grad, w, eps=1e-5):
    w = np.asarray(w, float).copy(); numerical = np.empty_like(w)
    for j in range(len(w)):
        plus, minus = w.copy(), w.copy(); plus[j] += eps; minus[j] -= eps
        numerical[j] = (f(plus)-f(minus))/(2*eps)
    analytical = np.asarray(grad(w))
    return float(np.linalg.norm(numerical-analytical)/max(1e-12, np.linalg.norm(numerical)+np.linalg.norm(analytical)))


def linear_loss(w, X, y): return mse(y, X @ w)
def linear_grad(w, X, y): return 2 * (X.T @ (X @ w - y)) / len(y)
def linear_lstsq(X, y): return np.linalg.lstsq(X, y, rcond=None)[0]


def spectral_norm_sq(X, iterations=35):
    """Power-method estimate, with safety margin for stable step sizes."""
    v = np.ones(X.shape[1]); v /= np.linalg.norm(v)
    for _ in range(iterations):
        z = X.T @ (X @ v)
        nz = np.linalg.norm(z)
        if nz < 1e-15: return 0.
        v = z / nz
    return 1.05 * float(np.linalg.norm(X @ v)**2)


def linear_gd(X, y, max_iter=5000, tol=1e-9, w0=None):
    w = np.zeros(X.shape[1]) if w0 is None else np.array(w0, dtype=float)
    L = 2 * spectral_norm_sq(X) / len(y)
    history = []
    for t in range(max_iter):
        w2 = w - linear_grad(w, X, y) / max(L, 1e-15)
        if t % max(1, max_iter//100) == 0: history.append(linear_loss(w, X, y))
        if np.linalg.norm(w2-w) < tol: w = w2; break
        w = w2
    return w, np.array(history), t+1


def pocket_pla(X, y, T, rng, w0=None, penalty='none', lam=0., log_every=1):
    """PLA updates; Pocket selects best visited weights by 0-1 error (+optional norm penalty).

    Penalized-pocket is a *selection heuristic*, NOT an optimizer of L1/L2 logistic loss.
    """
    w = np.zeros(X.shape[1]) if w0 is None else np.asarray(w0, float).copy()
    best = w.copy(); best_score = np.inf
    current_hist, pocket_hist = [], []; converged = False; updates = 0
    def obj(vec, err):
        norm = np.sum(vec[1:]**2) if penalty == 'l2' else np.sum(abs(vec[1:])) if penalty == 'l1' else 0.
        return err + lam * norm
    for t in range(T+1):
        bad = np.flatnonzero(classify(X @ w) != y)
        e = len(bad)/len(y)
        if obj(w, e) < best_score - 1e-14:
            best_score = obj(w, e); best = w.copy()
        if t % log_every == 0:
            current_hist.append(e); pocket_hist.append(error(y, classify(X @ best)))
        if len(bad) == 0: converged = True; break
        if t == T: break
        i = rng.choice(bad); w += y[i] * X[i]; updates += 1
    return dict(w=w, best=best, ein=np.asarray(current_hist), pocket_ein=np.asarray(pocket_hist),
                updates=updates, converged=converged, pocket_objective=best_score)


def sigmoid(z):
    z = np.asarray(z, dtype=float)
    pos = z >= 0; out = np.empty_like(z)
    out[pos] = 1/(1+np.exp(-z[pos])); ez = np.exp(z[~pos]); out[~pos] = ez/(1+ez)
    return out


def logistic_loss(w, X, y): return float(np.mean(np.logaddexp(0., -y*(X@w))))
def logistic_grad(w, X, y): return -(X.T @ (y*sigmoid(-y*(X@w))))/len(y)
def logistic_hessian(w, X, y):
    p = sigmoid(X@w); return X.T @ ((p*(1-p))[:, None] * X)/len(y)


def logistic_fit(X, y, penalty='none', lam=0., max_iter=350, tol=1e-7, method='lbfgs',
                 w0=None, lr=None):
    """Fit mean logistic loss + lambda ||w_nonbias||_{1,2}; no bias penalty.
    L1 uses proximal gradient; none/L2 use L-BFGS-B or batch GD.
    """
    w = np.zeros(X.shape[1]) if w0 is None else np.asarray(w0, float).copy()
    mask = np.ones(X.shape[1]); mask[0] = 0.
    if penalty == 'l1':
        L = spectral_norm_sq(X)/(4*len(y))
        step = 1./max(L, 1e-12)
        for t in range(max_iter):
            z = w - step*logistic_grad(w, X, y)
            nxt = z.copy(); nxt[1:] = soft_threshold(z[1:], step*lam)
            if np.linalg.norm(nxt-w) < tol: w = nxt; break
            w = nxt
        return w
    def objective(v): return logistic_loss(v, X, y) + (lam*np.sum(v[1:]**2) if penalty=='l2' else 0.)
    def grad(v): return logistic_grad(v, X, y) + (2*lam*mask*v if penalty=='l2' else 0.)
    if method == 'lbfgs':
        return minimize(objective, w, jac=grad, method='L-BFGS-B',
                        options={'maxiter': max_iter, 'ftol': tol}).x
    L = spectral_norm_sq(X)/(4*len(y)) + (2*lam if penalty=='l2' else 0.)
    step = (1./max(L, 1e-12)) if lr is None else lr
    for t in range(max_iter):
        nxt = w - step*grad(w)
        if np.linalg.norm(nxt-w) < tol: return nxt
        w = nxt
    return w


def soft_threshold(z, value): return np.sign(z)*np.maximum(np.abs(z)-value, 0.)


def fit_l2(X, y, lam=0., penalize_bias=False):
    """Minimize mean squared error + (lam/N)*||w_nonbias||^2."""
    A = X.T@X + lam*np.diag([1.]*X.shape[1] if penalize_bias else [0.]+[1.]*(X.shape[1]-1))
    b = X.T@y
    try: return cho_solve(cho_factor(A, check_finite=False), b, check_finite=False)
    except np.linalg.LinAlgError: return np.linalg.lstsq(A, b, rcond=None)[0]


def fit_l1_ista(X, y, lam=0., max_iter=2500, tol=1e-8, w0=None):
    """Minimize mean squared error + lam*sum(abs(w[1:])); bias unpenalized."""
    w = np.zeros(X.shape[1]) if w0 is None else np.asarray(w0,float).copy()
    step = len(y)/(2*max(spectral_norm_sq(X), 1e-15))
    for t in range(max_iter):
        z = w-step*linear_grad(w,X,y)
        nxt=z.copy(); nxt[1:]=soft_threshold(z[1:],step*lam)
        if np.linalg.norm(nxt-w)<tol: return nxt
        w=nxt
    return w


def mean_se(data, axis=0):
    a=np.asarray(data,float)
    return np.mean(a,axis=axis), np.std(a,axis=axis,ddof=1)/np.sqrt(a.shape[axis])


def hoeffding_radius(n, delta=.05):
    return np.sqrt(np.log(2/delta)/(2*n))


def linear_solve_method(X,y,method):
    if method=='normal_inverse': return np.linalg.inv(X.T@X)@(X.T@y)
    if method=='svd': return np.linalg.pinv(X)@y
    if method=='lstsq': return np.linalg.lstsq(X,y,rcond=None)[0]
    if method=='gd': return linear_gd(X,y,max_iter=3000)[0]
    if method=='lbfgs':
        return minimize(linear_loss,np.zeros(X.shape[1]),args=(X,y),
                        jac=linear_grad,method='L-BFGS-B',options={'maxiter':1000}).x
    raise ValueError(method)


def loo_ridge_closed(Z,y,lam):
    """Fast LOOCV MSE for mean squared-error ridge (lam/N weight decay)."""
    A=Z.T@Z+lam*np.diag([0.]+[1.]*(Z.shape[1]-1))
    H=Z@np.linalg.lstsq(A,Z.T,rcond=None)[0]
    w=fit_l2(Z,y,lam)
    return float(np.mean(((Z@w-y)/np.maximum(1.-np.diag(H),1e-12))**2))


def legendre_true_eout(w, target_coeffs, noise_variance=0.):
    """Exact E_x,epsilon[(sum_j w_j L_j(x)-f(x)-eps)^2], uniform x in [-1,1]."""
    Q=max(len(w),len(target_coeffs)); a=np.zeros(Q); b=np.zeros(Q)
    a[:len(w)]=w; b[:len(target_coeffs)]=target_coeffs
    return float(np.sum((a-b)**2/(2*np.arange(Q)+1))+noise_variance)


def sample_legendre_target(Qf,rng):
    a=rng.normal(size=Qf+1)
    return a/np.sqrt(np.sum(a*a/(2*np.arange(Qf+1)+1)))


def make_line_data(n,rng,w_target=None,p=0.):
    X=rng.uniform(-1,1,size=(n,2))
    if w_target is None:
        pts=rng.uniform(-1,1,(2,2))
        dx,dy=pts[1]-pts[0]
        if np.hypot(dx,dy)<1e-8: dx=1.
        w_target=np.array([pts[0,1]*dx-pts[0,0]*dy,dy,-dx]); w_target/=np.linalg.norm(w_target)
    Z=add_bias(X); clean=classify(Z@w_target); noisy=clean.copy()
    flip=rng.choice(n,size=int(round(p*n)),replace=False)
    noisy[flip]*=-1
    return Z,noisy,clean,w_target
