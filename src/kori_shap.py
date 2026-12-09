"""Valores SHAP en NumPy puro, sin las extensiones compiladas del paquete `shap`.

En Windows con Control inteligente de aplicaciones activo, el sistema bloquea las DLL sin
firma de `shap` (_kernel_lib, _cext) y `import shap` falla. Este módulo calcula lo mismo:

* tree_shap: SHAP intervencional exacto para árboles de scikit-learn (árbol o bosque),
  sobre la probabilidad de la clase positiva, promediando sobre un conjunto de referencia.
  Coincide con shap.TreeExplainer(feature_perturbation='interventional',
  model_output='probability').
* permutation_shap: estimador por permutaciones antitéticas para cualquier función
  (logística, TabPFN), equivalente al PermutationExplainer.

Fundamento (árbol, una referencia r): la salida f(x_S, r_~S) llega a una hoja si, para cada
variable de su camino, x o r cumplen la condición. Si solo x la cumple, la variable debe estar
en S (conjunto P); si solo r la cumple, no debe estar (conjunto N). El juego de esa hoja es
v·1[P ⊆ S, N ∩ S = ∅], cuyo valor de Shapley es v·|P|-1)!|N|!/(|P|+|N|)! para i ∈ P y
−v·|P|!(|N|-1)!/(|P|+|N|)! para i ∈ N.
"""
from math import factorial

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

_W = {}


def _weights(p, n):
    """Pesos de Shapley para P (positivo) y N (negativo) con |P| = p, |N| = n."""
    key = (p, n)
    if key not in _W:
        t = p + n
        wp = factorial(p - 1) * factorial(n) / factorial(t) if p else 0.0
        wn = factorial(p) * factorial(n - 1) / factorial(t) if n else 0.0
        _W[key] = (wp, wn)
    return _W[key]


def _leaf_boxes(tree, n_features, positive):
    """Para cada hoja: límites (lo, hi] por variable y P(clase positiva)."""
    t = tree.tree_
    lo_all, hi_all, val = [], [], []
    stack = [(0, np.full(n_features, -np.inf), np.full(n_features, np.inf))]
    while stack:
        node, lo, hi = stack.pop()
        left, right = t.children_left[node], t.children_right[node]
        if left == -1:
            v = t.value[node][0]
            lo_all.append(lo); hi_all.append(hi); val.append(v[positive] / v.sum())
            continue
        f, thr = t.feature[node], t.threshold[node]
        hl = hi.copy(); hl[f] = min(hi[f], thr)          # izquierda: x <= umbral
        lr = lo.copy(); lr[f] = max(lo[f], thr)          # derecha:   x >  umbral
        stack.append((left, lo, hl)); stack.append((right, lr, hi))
    return np.array(lo_all), np.array(hi_all), np.array(val)


def _tree_phi(boxes, x, refs):
    """SHAP de un árbol para un caso x, promediado sobre las referencias."""
    lo, hi, val = boxes
    in_x = (x > lo) & (x <= hi)                                        # hojas × variables
    in_r = (refs[:, None, :] > lo[None]) & (refs[:, None, :] <= hi[None])   # refs × hojas × variables
    in_x = np.broadcast_to(in_x, in_r.shape)
    ok = ~np.any(~in_x & ~in_r, axis=2)                                # hoja alcanzable
    P = in_x & ~in_r & ok[..., None]
    N = ~in_x & in_r & ok[..., None]
    p = P.sum(2); n = N.sum(2)
    wp = np.zeros(p.shape); wn = np.zeros(p.shape)
    for a, b in set(zip(p[ok].tolist(), n[ok].tolist())):
        m = ok & (p == a) & (n == b)
        wp[m], wn[m] = _weights(a, b)
    contrib = (P * (val[None, :, None] * wp[..., None]) - N * (val[None, :, None] * wn[..., None]))
    return contrib.sum(1).mean(0)


def tree_shap(model, X, background, positive_class=1):
    """SHAP intervencional exacto sobre P(clase positiva) para árbol o bosque de sklearn.
    Devuelve (valores [n_casos × n_variables], valor base)."""
    X = np.asarray(X, float); B = np.asarray(background, float)
    trees = model.estimators_ if isinstance(model, RandomForestClassifier) else [model]
    k = list(model.classes_).index(positive_class)
    boxes = [_leaf_boxes(t, X.shape[1], k) for t in trees]
    phi = np.zeros(X.shape)
    for i, x in enumerate(X):
        phi[i] = np.mean([_tree_phi(bx, x, B) for bx in boxes], axis=0)
    base = float(model.predict_proba(B)[:, k].mean())
    return phi, base


def is_tree(model):
    return isinstance(model, (RandomForestClassifier, DecisionTreeClassifier))


def permutation_shap(f, X, background, n_permutations=10, seed=42):
    """Estimador por permutaciones antitéticas: f(matriz) -> vector de salidas.
    Cada permutación se recorre hacia adelante y hacia atrás; la salida de cada coalición se
    promedia sobre las referencias. Devuelve (valores, valor base)."""
    X = np.asarray(X, float); B = np.asarray(background, float)
    rng = np.random.default_rng(seed)
    d = X.shape[1]; nb = len(B)
    base = float(np.mean(f(B)))
    phi = np.zeros(X.shape)
    for i, x in enumerate(X):
        acc = np.zeros(d); count = 0
        for _ in range(n_permutations):
            perm = rng.permutation(d)
            for order in (perm, perm[::-1]):
                rows = np.repeat(B[None], d + 1, axis=0)        # (d+1) coaliciones × refs × variables
                for step, j in enumerate(order):
                    rows[step + 1:, :, j] = x[j]
                out = f(rows.reshape(-1, d)).reshape(d + 1, nb).mean(1)
                acc[order] += np.diff(out); count += 1
        phi[i] = acc / count
    return phi, base
