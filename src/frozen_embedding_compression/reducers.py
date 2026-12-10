"""Dimensionality reducers behind one interface: fit_transform(X, y) and transform(X)."""

import pickle
import warnings

import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.preprocessing import LabelBinarizer
from sklearn.random_projection import GaussianRandomProjection


def target_dim(dim, ratio):
    """Number of kept dimensions."""
    return int(round(dim * ratio))


class Reducer:
    """Wraps a library estimator. Output is always float32."""

    def __init__(self, k, seed, **params):
        self.k, self.seed, self.params = k, seed, params

    def fit_transform(self, X, y):
        return self._fit_transform(X, y).astype(np.float32, copy=False)

    def transform(self, X):
        return self.model.transform(X).astype(np.float32, copy=False)

    def inference_arrays(self):
        """Arrays that transform() needs, or None when the whole object is needed."""
        return []

    def sizes(self):
        """(pickled size of the fitted estimator, float32 size of what transform needs)."""
        pickled = len(pickle.dumps(self.model, protocol=5))
        arrays = self.inference_arrays()
        if arrays is None:
            return pickled, pickled
        return pickled, 4 * sum(int(np.size(a)) for a in arrays)


class Original(Reducer):
    model = None

    def _fit_transform(self, X, y):
        return X

    def transform(self, X):
        return X

    def sizes(self):
        return 0, 0


class RandomSelection(Reducer):
    """Uniform random subset of the coordinates, without replacement."""

    def _fit_transform(self, X, y):
        rng = np.random.default_rng(self.seed)
        self.model = np.sort(rng.permutation(X.shape[1])[: self.k]).astype(np.int32)
        return self.transform(X)

    def transform(self, X):
        return X[:, self.model]

    def inference_arrays(self):
        return [self.model]


class GaussianRP(Reducer):
    def _fit_transform(self, X, y):
        self.model = GaussianRandomProjection(self.k, random_state=self.seed, **self.params)
        return self.model.fit_transform(X)

    def inference_arrays(self):
        return [self.model.components_]


class PCAReducer(Reducer):
    def _fit_transform(self, X, y):
        self.model = PCA(self.k, random_state=self.seed, **self.params)
        return self.model.fit_transform(X)

    def inference_arrays(self):
        return [self.model.components_, self.model.mean_]


class Anova(Reducer):
    def _fit_transform(self, X, y):
        self.model = SelectKBest(f_classif, k=self.k, **self.params)
        return self.model.fit_transform(X, y)

    def inference_arrays(self):
        return [np.empty(self.k)]  # only the selected indices


class PLS(Reducer):
    """PLS2 regression on one-hot labels; the representation is the X scores."""

    def _fit_transform(self, X, y):
        onehot = LabelBinarizer().fit_transform(y)
        if onehot.shape[1] == 1:  # LabelBinarizer collapses binary problems to one column
            onehot = np.hstack([1 - onehot, onehot])
        self.model = PLSRegression(self.k, **self.params)
        self.model.fit(X, onehot.astype(np.float64))
        return self.transform(X)

    def inference_arrays(self):
        return [self.model.x_rotations_, self.model._x_mean]


class UMAPReducer(Reducer):
    supervised = False

    def _fit_transform(self, X, y):
        from umap import UMAP

        with warnings.catch_warnings():
            # Expected: a fixed seed disables UMAP's parallel optimiser.
            warnings.filterwarnings("ignore", message="n_jobs value")
            self.model = UMAP(n_components=self.k, random_state=self.seed, n_jobs=1, **self.params)
            return self.model.fit_transform(X, y if self.supervised else None)

    def inference_arrays(self):
        return None  # transform() needs the training data, its graph and its embedding


class SupervisedUMAP(UMAPReducer):
    supervised = True


REDUCERS = {
    "original": Original,
    "random_selection": RandomSelection,
    "gaussian_rp": GaussianRP,
    "pca": PCAReducer,
    "umap": UMAPReducer,
    "anova": Anova,
    "pls": PLS,
    "supervised_umap": SupervisedUMAP,
}


def make_reducer(method, dim, ratio, cfg):
    k = target_dim(dim, ratio)
    return REDUCERS[method](k, cfg["seed"], **(cfg["methods"][method]["params"] or {}))


def warm_up(cfg):
    """Trigger Numba compilation so that it is not charged to the first timed UMAP fit.

    UMAP searches neighbours exactly below 4096 examples and with NN-descent from there on.
    The two paths compile different code, so both are exercised.
    """
    rng = np.random.default_rng(0)
    for n in (200, 4200):
        X = rng.normal(size=(n + 100, 16)).astype(np.float32)
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        y = np.arange(n) % 3
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for method in ("umap", "supervised_umap"):
                if method in cfg["methods"]:
                    reducer = make_reducer(method, 16, 0.25, cfg)
                    reducer.params = {**reducer.params, "n_epochs": 20}
                    reducer.fit_transform(X[:n], y)
                    reducer.transform(X[n:])
