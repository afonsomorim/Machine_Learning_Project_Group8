"""A search that fits each preparation once per fold: the course's CachedSearchCV, kept to the parts the project uses.

Taken from the course file preprocessing_week_14.py (CachedSearchCV, PreparedEstimator, LockedMemory and their
helpers), without the calibration option, the grid search and the methods the project does not call. The search runs as the wrapped
scikit-learn search would; only the fitted preparation is stored in a temporary folder and reused by every candidate.
"""

import contextlib
import copy
import os
import time
import uuid
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from joblib import Memory
from sklearn.base import BaseEstimator, clone, is_classifier
from sklearn.model_selection import ParameterSampler, RandomizedSearchCV, check_cv
from sklearn.utils import get_tags, indexable
from sklearn.utils.parallel import Parallel, delayed

try:
    from filelock import FileLock
except ImportError:  # without it two workers may fit the same entry together; no number changes
    FileLock = None


def _fit_preprocessor(preprocessor, X, y):
    """Fit a copy of the preparation and return it with the prepared rows; the cache key includes the rows."""
    fitted = clone(preprocessor)
    return fitted, fitted.fit_transform(X, y)


def _transform_preprocessor(preprocessor, X):
    """Prepare rows with a fitted preparation; its fitted state is part of the cache key."""
    return preprocessor.transform(X)


class PreparedEstimator(BaseEstimator):
    """A preparation and a model fitted together; a search may give it a cache to reuse the preparation."""

    def __init__(self, preprocessor, estimator, *, memory=None):
        """Store the unfitted preparation, the unfitted model and the optional cache."""
        self.preprocessor = preprocessor
        self.estimator = estimator
        self.memory = memory

    def __sklearn_tags__(self):
        """The tags of the model, so a search treats the pair as a classifier or a regressor."""
        tags = super().__sklearn_tags__()
        wrapped = get_tags(self.estimator)
        tags.estimator_type = wrapped.estimator_type
        tags.target_tags = wrapped.target_tags
        tags.classifier_tags = wrapped.classifier_tags
        tags.regressor_tags = wrapped.regressor_tags
        return tags

    def fit(self, X, y):
        """Fit the preparation on the rows given, then the model on the prepared rows."""
        fit_preprocessor = _fit_preprocessor if self.memory is None else self.memory.cache(_fit_preprocessor)
        self.preprocessor_, ready = fit_preprocessor(self.preprocessor, X, y)
        self.estimator_ = clone(self.estimator).fit(ready, y)
        if hasattr(self.estimator_, "classes_"):
            self.classes_ = self.estimator_.classes_
        return self

    def _model_input(self, X):
        """The rows prepared by the fitted preparation, read from the cache when there is one."""
        transform = _transform_preprocessor if self.memory is None else self.memory.cache(_transform_preprocessor)
        return transform(self.preprocessor_, X)

    def predict(self, X):
        """Predict through the fitted preparation and model."""
        return self.estimator_.predict(self._model_input(X))

    def predict_proba(self, X):
        """Class probabilities through the fitted preparation and model."""
        return self.estimator_.predict_proba(self._model_input(X))


class LockedMemory(Memory):
    """A joblib Memory that computes each cache entry once, even when several workers ask for it together."""

    def cache(self, func=None, ignore=None, *args, **kwargs):
        """Cache `func` in `location`; a lock per entry makes a second worker wait for the first one's result."""
        if func is None or self.location is None:
            return super().cache(func, ignore, *args, **kwargs)
        folder = os.path.join(self.location, "locked")
        os.makedirs(folder, exist_ok=True)
        code = func.__code__
        # the entry is named by the function's code and the call's arguments, never by the source file
        identity = (func.__module__, func.__qualname__, code.co_code, repr(code.co_consts), code.co_names)
        left_out = set(ignore or ())

        def cached(*call_args, **call_kwargs):
            """Read the stored result of this call, or compute and store it under the lock."""
            kept = {name: value for name, value in call_kwargs.items() if name not in left_out}
            key = joblib.hash((identity, call_args, kept))
            path = os.path.join(folder, key + ".pkl")
            if os.path.exists(path):
                return _load(path)
            with (FileLock(os.path.join(folder, key + ".lock")) if FileLock is not None else contextlib.nullcontext()):
                if os.path.exists(path):   # another worker stored it while this one waited
                    return _load(path)
                result = func(*call_args, **call_kwargs)
                partial = path + "." + uuid.uuid4().hex + ".tmp"   # written whole, then renamed into place
                joblib.dump(result, partial)
                os.replace(partial, path)
                return result

        return cached


def _load(path, attempts=20):
    """Read a stored cache entry, waiting and trying again while Windows briefly holds the file open."""
    for attempt in range(attempts):
        try:
            return joblib.load(path)
        except PermissionError:   # another process (a worker or the virus scanner) has the file open
            if attempt == attempts - 1:
                raise
            time.sleep(0.5)


def _search_rows(values, positions):
    """The rows at `positions` of a pandas object or an array."""
    return values.iloc[positions] if hasattr(values, "iloc") else values[positions]


def _same_folds_every_call(cv):
    """True when `cv.split` returns the same folds each time; time-ordered folds have no seed and always do."""
    seed = getattr(cv, "random_state", 0)
    if isinstance(seed, np.random.RandomState):
        return False
    return seed is not None or getattr(cv, "shuffle", True) is False


def _prepare_rows(memory, preprocessor, X_fit, y_fit, X_score):
    """Fill the cache for one preparation and one fold: the fit, then the transform of the validation rows."""
    fit = memory.cache(_fit_preprocessor)
    fit(preprocessor, X_fit, y_fit)   # computes and stores the entry
    fitted, _ = fit(preprocessor, X_fit, y_fit)   # reads the stored copy, which the later transforms are keyed by
    memory.cache(_transform_preprocessor)(fitted, X_score)


class CachedSearchCV(BaseEstimator):
    """Run a random search of a PreparedEstimator so that no preparation is fitted twice on the same rows.

    A random search with an integer `random_state` lists its candidates before it runs, so each
    distinct preparation is fitted once per inner fold first, and every fit inside the search reads it from a
    temporary cache, removed when the search ends. The results are those of the search run without the cache.
    """

    def __init__(self, search):
        """Store the search to run."""
        self.search = search

    def __sklearn_tags__(self):
        """The tags of the wrapped search."""
        return copy.deepcopy(get_tags(self.search))

    def _candidates(self, search):
        """The candidates the search will score, or None when it chooses them as it goes."""
        if isinstance(search, RandomizedSearchCV) and isinstance(search.random_state, (int, np.integer)):
            return list(ParameterSampler(search.param_distributions, search.n_iter, random_state=search.random_state))
        return None

    def _prewarm(self, search, memory, X, y):
        """Fit every distinct preparation once per inner fold, in parallel, before the search runs."""
        candidates = self._candidates(search)
        base = search.estimator
        cv = check_cv(search.cv, y, classifier=is_classifier(base))
        if candidates is None or not isinstance(base, PreparedEstimator) or not _same_folds_every_call(cv):
            return
        X, y = indexable(X, y)
        settings = {}
        for candidate in candidates:   # the distinct preparations among the candidates
            model = clone(base).set_params(**clone(candidate, safe=False))
            settings.setdefault(joblib.hash(model.preprocessor), model.preprocessor)
        splits = list(cv.split(X, y))
        Parallel(n_jobs=search.n_jobs)(
            delayed(_prepare_rows)(memory, preprocessor, _search_rows(X, fit_at), _search_rows(y, fit_at),
                                   _search_rows(X, score_at))
            for preprocessor in settings.values() for fit_at, score_at in splits)

    def fit(self, X, y=None):
        """Run the search with a temporary cache of the preparation and keep its results."""
        search = clone(self.search)
        estimator = getattr(search, "estimator", None)
        cached = (estimator is not None and "memory" in estimator.get_params(deep=False)
                  and estimator.get_params(deep=False)["memory"] is None)
        with TemporaryDirectory(prefix="prepared-search-") as location:
            if cached:
                memory = LockedMemory(location, verbose=0)
                search.set_params(estimator__memory=memory)
                self._prewarm(search, memory, X, y)
            search.fit(X, y)
            if cached:   # the folder is removed on leaving: no fitted model may keep a handle on it
                search.set_params(estimator__memory=None)
                if hasattr(search, "best_estimator_"):
                    search.best_estimator_.set_params(memory=None)
        # the search's results (best_estimator_, best_params_, best_score_, cv_results_ ...) on the wrapper
        for name, value in vars(search).items():
            if name.endswith("_") and not name.startswith("_"):
                setattr(self, name, value)
        return self
