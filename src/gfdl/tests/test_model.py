
import numpy as np
import pytest
from numpy.testing import assert_allclose
from sklearn import config_context
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer, load_digits, make_classification
from sklearn.externals import array_api_extra as xpx
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils._array_api import (
    _atol_for_type,
    move_to,
    yield_namespace_device_dtype_combinations,
)
from sklearn.utils._testing import (
    _array_api_for_tests,
    skip_if_array_api_compat_not_configured,
)
from sklearn.utils.estimator_checks import (
    parametrize_with_checks,
)
from ucimlrepo import fetch_ucirepo

from gfdl.activations import ACTIVATIONS
from gfdl.model import EnsembleGFDLClassifier, GFDLClassifier
from gfdl.weights import WEIGHTS


@pytest.mark.parametrize(
       "hidden_layer_sizes",
       [(10,), (10, 10), (5, 10, 15, 20), (100,)]
       )
@pytest.mark.parametrize("n_classes", [2, 5])
@pytest.mark.parametrize("direct_links", [0, 1])
@pytest.mark.parametrize("activation", ACTIVATIONS.keys())
@pytest.mark.parametrize("weight_scheme", WEIGHTS.keys())
def test_model(hidden_layer_sizes, n_classes, activation, weight_scheme, direct_links):
    N, d = 60, 10
    X, y = make_classification(n_samples=N,
                               n_features=d,
                               n_classes=n_classes,
                               n_informative=8,
                               random_state=42)

    model = GFDLClassifier(hidden_layer_sizes, activation, weight_scheme,
                           direct_links, 0)

    model.fit(X, y)

    assert len(model.W_) == len(hidden_layer_sizes)
    assert model.W_[0].T.shape == (d, hidden_layer_sizes[0])

    for layer, w, b, i in zip(
        hidden_layer_sizes[1:],
        model.W_[1:],
        model.b_[1:],
        range(len(model.W_) - 1), strict=False
        ):
        assert w.T.shape == (hidden_layer_sizes[i], layer)
        assert b.shape == (layer,)

    if direct_links:
        assert model.coeff_.shape == (
            sum(hidden_layer_sizes) + d, len(np.arange(n_classes))
            )
    else:
        assert model.coeff_.shape == (sum(hidden_layer_sizes),
                                      len(np.arange(n_classes)))

    pred = model.predict(X[:10])
    assert set(np.unique(pred)).issubset(set(np.arange(n_classes)))
    np.testing.assert_array_equal(np.unique(y), np.arange(n_classes))

    P = model.predict_proba(X[:10])
    np.testing.assert_allclose(P.sum(axis=1), 1.0, atol=1e-6)
    assert (P >= 0).all() and (P <= 1).all()
    np.testing.assert_array_equal(pred, model.classes_[np.argmax(P, axis=1)])


@pytest.mark.parametrize("weight_scheme", WEIGHTS.keys())
@pytest.mark.parametrize(
        "hidden_layer_size",
        [(10,), (2, 3, 2, 1), (5, 10, 15, 20, 15, 10), (100,)]
        )
def test_multilayer_math(weight_scheme, hidden_layer_size):

    N, d = 60, 10
    X, y = make_classification(n_samples=N,
                               n_features=d,
                               n_classes=3,
                               n_informative=8,
                               random_state=42)

    model = GFDLClassifier(
        hidden_layer_sizes=hidden_layer_size,
        activation="identity",
        weight_scheme=weight_scheme,
        direct_links=False,
        seed=0
        )

    model.fit(X, y)

    enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    Y = enc.fit_transform(y.reshape(-1, 1))

    # collapsing weights and biases for representation as linear operation
    weights = [w.T for w in model.W_]
    Ts, cs = [], []
    T = np.eye(X.shape[1])
    c = np.zeros((X.shape[1],))

    for w, b in zip(weights, model.b_, strict=False):
        T = T @ w
        c = c @ w + b
        Ts.append(T)
        cs.append(c)

    # design matrix with ALL layers concatenated
    expected_phi = np.hstack([X @ T_l + c_l for T_l, c_l in zip(Ts, cs, strict=False)])

    expected_beta = np.linalg.pinv(expected_phi) @ Y

    np.testing.assert_allclose(model.coeff_, expected_beta)


@pytest.mark.parametrize("hidden_layer_sizes, activation, weight_scheme, exp_auc", [
    # when direct links are absent (ELM), we expect the
    # ROC AUC to increase with multi-layer network complexity
    # up to a reasonable degree, when the width of the layers is
    # quite small
     ((2,), "relu", "uniform", 0.5608145371438336),
     ((2, 2), "relu", "uniform", 0.5686688880345168),
     # start hitting diminishing returns here:
     ((2, 2, 2, 2), "relu", "uniform", 0.5686688880345168),
     ((2, 2, 2, 2, 2, 2, 2), "relu", "uniform", 0.5686688880345168),
     # effectively no improvement here:
     ((2, 2, 2, 2, 2, 2, 2, 2, 2), "relu", "uniform", 0.5686688880345168),
     ]
 )
def test_multilayer_progression(weight_scheme,
                                hidden_layer_sizes,
                                activation,
                                exp_auc):
    X, y = make_classification(n_samples=400,
                               n_features=100,
                               n_classes=5,
                               n_informative=26,
                               random_state=42,
                               class_sep=0.5)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                        random_state=0)
    model = GFDLClassifier(
        hidden_layer_sizes=hidden_layer_sizes,
        activation=activation,
        weight_scheme=weight_scheme,
        direct_links=False,
        seed=0
        )
    model.fit(X_train, y_train)
    y_score = model.predict_proba(X_test)
    actual_auc = roc_auc_score(y_test, y_score, multi_class="ovo")
    assert_allclose(actual_auc, exp_auc)


@pytest.mark.parametrize(
        "Classifier, target",
        [(GFDLClassifier, 0.7151765895255049), (EnsembleGFDLClassifier, 0.7147)]
        )
def test_against_shi2021(Classifier, target):
    # test multilayer classification against
    # the results given in Shi et al. (2021) DOI 10.1016/j.patcog.2021.107978
    # dataset obtained from UCI ML repo
    abalone = fetch_ucirepo(id=1)

    X = abalone.data.features
    y = abalone.data.targets

    X = X.assign(
            Sex=lambda d: d["Sex"].map({"M": 0, "F": 1, "I": 2}).astype("int8")
            )

    X, y = np.array(X), np.array(y).reshape(-1)

    # Shi et al. only use 3 classes, but all samples are used, which implies binning
    # they do not specify the bins used, so I used my best judgement
    y = np.digitize(y, bins=[7, 11])

    # Shi et al. used half of the titanic dataset to tune
    # so I assumed they did the same for this dataset
    _, X_eval, _, y_eval = train_test_split(
        X, y, test_size=0.5, random_state=0)

    # Shi et al. used 4 folds on the titanic dataset
    # I inferred that they also used 4 folds for this dataset
    K = 4

    # X_tune and y_tune were used to find the hyperparameters
    # using Shi et al.'s two-stage tuning method, disregarding
    # parameter C and tuning the activation function instead
    """
    For RVFL based models, we use a two-stage tuning method to obtain
    their best hyperparameter configurations. The two-stage tuning can be
    performed by the following steps: 1) Fix the number layers to 2, and
    then select the optimal number of neurons (N*) and regularization
    parameter (C*) using a coarse range for N and C. 2) Tune the number
    of layers and fine tune the N, C parameters by considering only a fine
    range in the neighborhood of N* and C*.

    Shi et al. (2021) https://doi.org/10.1016/j.patcog.2021.107978
    """

    # values determined using method outlined above
    hidden_layer_sizes = [512, 512]
    reg = 16

    model = Classifier(
        hidden_layer_sizes=hidden_layer_sizes,
        activation="relu",
        weight_scheme="uniform",
        reg_alpha=reg,
        seed=0
        )

    scl = StandardScaler()

    # The actual splits used in the paper were not specified
    skf = StratifiedKFold(n_splits=K, shuffle=True, random_state=42)

    acc = 0
    for train_index, test_index in skf.split(X_eval, y_eval):
        X_train = X_eval[train_index]
        y_train = y_eval[train_index]
        X_test = X_eval[test_index]
        y_test = y_eval[test_index]

        model.fit(scl.fit_transform(X_train), y_train)

        y_hat = model.predict(scl.transform(X_test))

        acc += accuracy_score(y_test, y_hat)

    acc /= K

    # not an exact match because they don't specify their activation
    # nor do they mention the best hyperparameter configuration
    # and they're using ridge

    # tightest bound for both rel and abs
    # values in paper:
    # dRVFL accuracy: 66.33%
    # edRVFL accuracy: 65.81%
    assert acc == pytest.approx(target, rel=1e-4, abs=0)


@pytest.mark.parametrize("hidden_layer_sizes, class_sep, seed",
    [
        # with a single layer there is only one ensemble member, so
        # "soft" (mean of probabilities) and "hard" (majority vote)
        # aggregation are mathematically identical
        # see: gh-161
        ((5,), 1., 0),
        ((5,), 1., 1),
        # the "soft" and "hard" ensemble estimators should provide
        # predictions that agree for most seeds when the data is well-separated
        # see: gh-162
        ((5, 5), 8., 2),
        ((5, 5), 8., 3),
        ((5, 5), 64., 4),
        ((5, 5), 64., 5),
        ((5, 5, 5), 8., 6),
        ((5, 5, 5), 8., 7),
        ((5, 5, 5), 64., 8),
        ((5, 5, 5), 64., 9),
    ]
)
def test_soft_and_hard(hidden_layer_sizes,
                       class_sep,
                       seed,
                       ):
    # NOTE: The "soft" approach takes the mean over layers and then the argmax.
    # The "hard" approach takes the argmax per layer and then majority vote.
    # The parametrized cases concern a) single layers where these approaches
    # are mathematically equivalent, and b) well-separated classes where the
    # approaches in deep RVFL networks should agree with high probability.
    # See https://github.com/lanl/GFDL/pull/157/changes#r4646145951
    # See: gh-161 and gh162
    N, d = 60, 10
    X, y = make_classification(n_samples=N,
                               n_features=d,
                               n_classes=3,
                               n_informative=8,
                               class_sep=class_sep,
                               random_state=seed)

    X_train, X_test, y_train, _ = train_test_split(X, y, test_size=0.2,
                                                        random_state=seed)

    model = EnsembleGFDLClassifier(
        hidden_layer_sizes=hidden_layer_sizes,
        activation="tanh",
        weight_scheme="uniform",
        seed=seed,
        reg_alpha=0.1
    )
    model.fit(X_train, y_train)

    y_soft = model.predict(X_test)

    P = model.predict_proba(X_test)
    y_from_mean = model.classes_[np.argmax(P, axis=1)]
    np.testing.assert_equal(y_soft, y_from_mean)

    model.voting = "hard"
    y_hard = model.predict(X_test)

    np.testing.assert_equal(y_soft, y_hard)


def test_hard_vote_proba_error():
    X, y = make_classification(n_samples=60,
                               n_features=10,
                               n_classes=3,
                               n_informative=8,
                               random_state=0)
    X_train, X_test, y_train, _ = train_test_split(X, y, test_size=0.2,
                                                        random_state=0)
    model = EnsembleGFDLClassifier(
        hidden_layer_sizes=(5, 5, 5),
        activation="tanh",
        weight_scheme="uniform",
        seed=0,
        reg_alpha=0.1,
        voting="hard",
    )
    model.fit(X_train, y_train)
    with pytest.raises(AttributeError, match="predict_proba"):
        model.predict_proba(X_test)


@pytest.mark.parametrize("alpha", [None, 0.1])
def test_soft_and_hard_can_differ(alpha):
    N, d = 60, 10
    X, y = make_classification(n_samples=N,
                               n_features=d,
                               n_classes=3,
                               n_informative=8,
                               random_state=0)

    X_train, X_test, y_train, _ = train_test_split(X, y, test_size=0.2,
                                                        random_state=0)

    # adding more layers (heads) increases the chance of disagreement
    # between the two voting methods
    model = EnsembleGFDLClassifier(
        hidden_layer_sizes=(3, 3, 3, 3),
        activation="tanh",
        weight_scheme="uniform",
        seed=0,
        reg_alpha=alpha
    )
    model.fit(X_train, y_train)
    y_soft = model.predict(X_test)
    model.voting = "hard"
    y_hard = model.predict(X_test)
    difference = [
        True, True, True, True, True, True, True, True, True, True, False, True
        ]

    np.testing.assert_array_equal(y_soft == y_hard, difference)


@pytest.mark.parametrize("Classifier", [GFDLClassifier, EnsembleGFDLClassifier])
def test_invalid_activation_weight(Classifier):
    X = np.zeros((30, 4))
    y = np.arange(30) % 2
    invalid_act = Classifier(hidden_layer_sizes=(100,),
                             activation="bogus_activation",
                             weight_scheme="uniform")
    invalid_weight = Classifier(hidden_layer_sizes=(100,),
                                activation="identity",
                                weight_scheme="bogus_weight")
    # the sklearn estimator API bans input validation in __init__,
    # so we need to call fit() for error handling to kick in:
    # https://scikit-learn.org/stable/developers/develop.html#developing-scikit-learn-estimators
    with pytest.raises(ValueError, match="is not supported"):
        invalid_act.fit(X, y)
    with pytest.raises(ValueError, match="is not supported"):
        invalid_weight.fit(X, y)


@pytest.mark.parametrize("Classifier", [GFDLClassifier, EnsembleGFDLClassifier])
def test_invalid_alpha(Classifier):
    # the sklearn estimator API bans input validation in __init__,
    # so we need to call fit() for error handling to kick in:
    # https://scikit-learn.org/stable/developers/develop.html#developing-scikit-learn-estimators
    X = np.zeros((30, 4))
    y = np.arange(30) % 2
    bad_est = Classifier(hidden_layer_sizes=100,
                             activation="identity",
                             weight_scheme="uniform",
                             reg_alpha=-10)
    with pytest.raises(ValueError, match=r"Negative reg\_alpha"):
        bad_est.fit(X, y)
    with pytest.raises(ValueError, match=r"Negative reg\_alpha"):
        bad_est.partial_fit(X, y)


@pytest.mark.parametrize("""hidden_layer_sizes,
                            n_classes,
                            activation,
                            weight_scheme,
                            alpha,
                            exp_proba_shape,
                            exp_proba_median,
                            exp_proba_min""", [

                    # expected values are from graforvfl library
                    ([10,], 2, "relu", "uniform", None, (20, 2), 0.5,
                     0.04256189956415355),
                    ([100,], 2, "tanh", "normal", None, (20, 2), 0.5,
                     0.061919484356713454),
                    ([10,], 5, "softmax", "lecun_uniform", None, (20, 5),
                     0.1862345755899256, 0.09740193513985157),
                    ([10,], 2, "relu", "uniform", 0.5, (20, 2), 0.5,
                     0.04512622417696982),
                    ([10,], 2, "relu", "normal", 0.5, (20, 2),
                     0.49999999999999994, 0.11643903626867967),
                    ([10,], 2, "relu", "he_uniform", 0.5, (20, 2), 0.5,
                     0.08891924951952651),
                    ([10,], 2, "relu", "lecun_uniform", 0.5, (20, 2), 0.5,
                     0.08923148153863848),
                    ([10,], 2, "relu", "glorot_uniform", 0.5, (20, 2),
                     0.5, 0.09199462481125405),
                    ([10,], 2, "relu", "he_normal", 0.5, (20, 2), 0.5,
                     0.11633692343116278),
                    ([10,], 2, "relu", "lecun_normal", 0.5, (20, 2), 0.5,
                     0.11624825536250911),
                    ([10,], 2, "relu", "glorot_normal", 0.5, (20, 2), 0.5,
                     0.1026536403586469),
                    ([100,], 5, "relu", "normal", 1, (20, 5), 0.17803975775026254,
                     0.01178225120243621),
                    ([100,], 5, "tanh", "normal", 1, (20, 5), 0.1860816018274994,
                     0.05951656780346177),
                    ([100,], 5, "sigmoid", "normal", 1, (20, 5), 0.18204659998073136,
                     0.0796231239205672),
                    ([100,], 5, "softmax", "normal", 1, (20, 5), 0.19114402046999202,
                     0.10557168403764358),
                    ([100,], 5, "softmin", "normal", 1, (20, 5), 0.18681892050791837,
                     0.09407903240027304),
                    ([100,], 5, "log_sigmoid", "normal", 1, (20, 5),
                     0.17561753058760513, 0.03174874292818908),
                    ([100,], 5, "log_softmax", "normal", 1, (20, 5),
                     0.18637260289185248, 0.10904143054441147),
])
def test_classification_against_grafo(hidden_layer_sizes, n_classes, activation,
                                      weight_scheme, alpha, exp_proba_shape,
                                      exp_proba_median, exp_proba_min):
    # test binary and multi-class classification against expected values
    # from the open source graforvfl library on some synthetic
    # datasets
    X, y = make_classification(n_classes=n_classes,
                               n_informative=8, random_state=0)
    X_train, X_test, y_train, _ = train_test_split(X, y, test_size=0.2,
                                                        random_state=0)
    model = GFDLClassifier(hidden_layer_sizes=hidden_layer_sizes,
                 activation=activation,
                 weight_scheme=weight_scheme,
                 direct_links=1,
                 seed=0,
                 reg_alpha=alpha)
    model.fit(X_train, y_train)

    actual_proba = model.predict_proba(X_test)
    actual_proba_shape = actual_proba.shape
    actual_proba_median = np.median(actual_proba)
    actual_proba_min = np.min(actual_proba)

    np.testing.assert_allclose(actual_proba_shape, exp_proba_shape)
    np.testing.assert_allclose(actual_proba_median, exp_proba_median)
    np.testing.assert_allclose(actual_proba_min, exp_proba_min)


@parametrize_with_checks([GFDLClassifier(), EnsembleGFDLClassifier()])
def test_sklearn_api_conformance(estimator, check):
    check(estimator)


@pytest.mark.parametrize("estimator", [
    GFDLClassifier, EnsembleGFDLClassifier
])
def test_preserve_class_inputs(estimator):
    # see: gh-111
    clf = estimator(seed=0)
    actual = clf.get_params()
    expected = {"activation": "identity",
                "hidden_layer_sizes": (100,),
                "reg_alpha": None,
                "rtol": None,
                "seed": 0,
                "voting": "soft",
                "weight_scheme": "uniform",
                "direct_links": True}
    for k, v in actual.items():
        if k in expected:
            assert v == expected[k]
            assert isinstance(v, type(expected[k]))


@pytest.mark.parametrize("reg_alpha, rtol, expected_acc, expected_roc", [
    (0.1, 1e-15, 0.9138888888888889, 0.9885431331804864),
    (None, 1e-15, 0.19166666666666668, 0.5191866735168135),
    (None, 1e-3, 0.8833333333333333, 0.9805278810208974),
])
def test_rtol_classifier(reg_alpha, rtol, expected_acc, expected_roc):
    # For Moore-Penrose, a large singular value cutoff (rtol)
    # may be required to achieve reasonable results. This test
    # showcases that a default low cut off leads to almost random classification
    # output for the Digits datasets which is alleviated by increasing the cut off.
    # This cut off has no effect on ridge solver.
    data = load_digits()
    X, y = data.data, data.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                        random_state=0)

    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = GFDLClassifier(hidden_layer_sizes=[800] * 10,
            activation="softmax",
            weight_scheme="normal",
            seed=0,
            reg_alpha=reg_alpha,
            rtol=rtol)
    model.fit(X_train_s, y_train)

    y_hat_cur = model.predict(X_test_s)
    y_hat_cur_proba = model.predict_proba(X_test_s)

    acc_cur = accuracy_score(y_test, y_hat_cur)
    roc_cur = roc_auc_score(y_test, y_hat_cur_proba, multi_class="ovo")

    np.testing.assert_allclose(acc_cur, expected_acc)
    np.testing.assert_allclose(roc_cur, expected_roc,
                               rtol=1e-4
                               )


@pytest.mark.parametrize("reg_alpha, rtol, expected_acc, expected_roc", [
    (5.0, 1e-15, 0.7472222222222222, 0.9544467203797617),
    # NOTE: AUROC values less than 0.50 (worse than random guessing)
    # are typical for this choice of parameters.
    # See https://github.com/lanl/GFDL/pull/157/changes#r4648290534.
    (None, 1e-15, 0.12777777777777777, 0.4982729670305482),
    (None, 1e-3, 0.9583333333333334, 0.9916851451257197),
])
def test_rtol_ensemble(reg_alpha, rtol, expected_acc, expected_roc):
    # For Moore-Penrose, a large singular value cutoff (rtol)
    # may be required to achieve reasonable results. This test
    # showcases that a default low cut off leads to almost random classification
    # output for the Digits datasets which is alleviated by increasing the cut off.
    # This cut off has no effect on ridge solver.
    data = load_digits()
    X, y = data.data, data.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2,
                                                        random_state=0)

    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    model = EnsembleGFDLClassifier(hidden_layer_sizes=[2000] * 2,
            activation="relu",
            weight_scheme="uniform",
            seed=0,
            reg_alpha=reg_alpha,
            rtol=rtol)
    model.fit(X_train_s, y_train)

    y_hat_cur = model.predict(X_test_s)
    y_hat_cur_proba = model.predict_proba(X_test_s)

    acc_cur = accuracy_score(y_test, y_hat_cur)
    roc_cur = roc_auc_score(y_test, y_hat_cur_proba, multi_class="ovo")

    np.testing.assert_allclose(acc_cur, expected_acc)
    np.testing.assert_allclose(roc_cur, expected_roc, atol=1e-05)


@pytest.mark.parametrize("hidden_layer_sizes", [(10,), (5, 5)])
@pytest.mark.parametrize("n_classes", [2, 5])
@pytest.mark.parametrize("activation", ACTIVATIONS.keys())
@pytest.mark.parametrize("weight_init", list(WEIGHTS.keys())[1:])
@pytest.mark.parametrize("alpha", [None, 0.1, 0.5, 1])
@pytest.mark.parametrize(
    "Classifier, direct_links, attr",
    [
        (GFDLClassifier, True, "coeff_"),
        (GFDLClassifier, False, "coeff_"),
        (EnsembleGFDLClassifier, None, "coeffs_"),
    ],
)
def test_partial_fit(
    Classifier,
    hidden_layer_sizes,
    direct_links,
    n_classes,
    activation,
    weight_init,
    alpha,
    attr
):
    # Test equivalence between partial_fit() and fit().
    # Compare predictions for Moore-Penrose (alpha=None) instead of
    # checking coeffs. The pinv solver uses rtol to cut off singular
    # values of D for fit(), and of D.T @ D for partial_fit(). This can
    # lead to removing different near-null directions and hence different
    # coefficients. This barely impacts predictions, as those near-null
    # directions contribute almost nothing to D @ beta. Ridge is unaffected
    # by this issue, so we can continue to compare coefficients.

    # partial_fit is equivalent to accumulating normal equations
    X, y = make_classification(
        n_samples=500,
        n_features=20,
        n_informative=10,
        n_redundant=5,
        n_classes=n_classes,
        random_state=0,
    )
    X_train, X_test, y_train, _ = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=0
    )

    kwargs = {
        "hidden_layer_sizes": hidden_layer_sizes,
        "activation": activation,
        "weight_scheme": weight_init,
        "seed": 0,
        "reg_alpha": alpha,
    }
    if direct_links is not None:
        kwargs["direct_links"] = direct_links

    ff_model = Classifier(**kwargs)
    pf_model = clone(ff_model)

    ff_model.fit(X_train, y_train)

    classes = np.unique(y)
    batch = 25
    for start in range(0, len(X_train), batch):
        end = min(start + batch, len(X_train))
        Xb = X_train[start:end]
        yb = y_train[start:end]
        if start == 0:
            pf_model.partial_fit(Xb, yb, classes=classes)
        else:
            pf_model.partial_fit(Xb, yb)

    if alpha is None:
        for X_eval in (X_train, X_test):
            assert_allclose(
                pf_model.predict_proba(X_eval), ff_model.predict_proba(X_eval),
                rtol=1e-5, atol=1e-3
                )
    else:
        assert_allclose(
            getattr(pf_model, attr), getattr(ff_model, attr), rtol=1e-5, atol=1e-3
            )


@pytest.mark.parametrize(
    "Classifier, ridge_alpha, rcond, expected",
    [
        # NOTE: for Moore-Penrose, a large singular value
        # cutoff (rcond) or alpha regularization is required
        # to achieve reasonable accuracy
        # Without rtol or reg accuracy ~= 0.7105
        # With reg accuracy ~= 0.9649
        # With rtol accuracy ~= 0.9561
        (GFDLClassifier, 5, None, 0.9649122807017544),
        (GFDLClassifier, None, None, 0.7105263157894737),
        (GFDLClassifier, None, 1e-3, 0.956140350877193),

        # NOTE: for Moore-Penrose, a large singular value
        # cutoff (rcond) or alpha regularization is required
        # to achieve reasonable accuracy
        # Without rtol or reg accuracy ~= 0.8333
        # With reg accuracy ~= 0.9737
        # With rtol accuracy ~= 0.9561
        (EnsembleGFDLClassifier, 5, None, 0.9736842105263158),
        (EnsembleGFDLClassifier, None, None, 0.8333333333333334),
        (EnsembleGFDLClassifier, None, 1e-3, 0.956140350877193),
        # NOTE: this behavior may be exacerbated by using shallower,
        # wider networks
        # With this dataset in particular we're achieving better accuracies
        # with smaller architectures, but for the sake of this test
        # we're using a shallow and wide architecture
    ],
)
def test_partial_fit_performance(Classifier, ridge_alpha, rcond, expected):
    X, y = load_breast_cancer(return_X_y=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=True
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    classes = np.unique(y)

    model = Classifier(
        hidden_layer_sizes=[500]
        * 3,  # partial_fit is slow so smaller network for speed
        activation="tanh",
        weight_scheme="uniform",
        seed=0,
        reg_alpha=ridge_alpha,
        rtol=rcond,
    )

    batch = 20
    for start in range(0, X_train.shape[0], batch):
        end = min(start + batch, X_train.shape[0])
        if start == 0:
            model.partial_fit(X_train[start:end], y_train[start:end], classes=classes)
        else:
            model.partial_fit(X_train[start:end], y_train[start:end])

    actual = model.score(X_test, y_test)
    # RandomForestClassifier() with default params scores 0.973 here
    # RVFL with above params scores comparatively:
    assert_allclose(actual, expected)


@pytest.mark.parametrize("Classifier", [GFDLClassifier, EnsembleGFDLClassifier])
def test_partial_fit_classes_error(Classifier):
    # Test partial_fit error handling.
    X, y = make_classification(n_samples=50, n_features=10, n_classes=2, random_state=0)
    clf = Classifier(seed=0)

    with pytest.raises(TypeError, match="Classes must not be None"):
        # classes parameter is required for first partial_fit call
        clf.partial_fit(X[:25], y[:25])

    clf.partial_fit(X[:25], y[:25], classes=np.array([0, 1]))
    y_bad = y[25:].copy()
    y_bad[0] = 2
    with pytest.raises(ValueError, match="Expected only labels in classes_"):
        # Raised when unseen classes are passed after initial partial_fit call
        clf.partial_fit(X[25:], y_bad)


@pytest.mark.parametrize(
    "Classifier, attr",
    [
        (GFDLClassifier, "coeff_"),
        (EnsembleGFDLClassifier, "coeffs_"),
    ],
)
def test_batch_order_invariance(Classifier, attr):
    # Order-invariance test for partial_fit
    X, y = make_classification(
        n_samples=400,
        n_features=20,
        n_informative=10,
        n_redundant=5,
        n_classes=2,
        random_state=0,
    )

    ff_model = Classifier(seed=0, reg_alpha=0.1)
    pf_model = clone(ff_model)

    ff_model.fit(X, y)

    classes = np.unique(y)
    batch = 25
    rng = np.random.default_rng(0)
    indices = rng.permutation(np.arange(0, len(X), batch))
    for start in indices:
        end = min(start + batch, len(X))
        Xb = X[start:end]
        yb = y[start:end]
        if start == indices[0]:
            pf_model.partial_fit(Xb, yb, classes=classes)
        else:
            pf_model.partial_fit(Xb, yb)

    assert_allclose(
        getattr(pf_model, attr), getattr(ff_model, attr), rtol=4e-8, atol=2e-10
        )


@pytest.mark.parametrize(
    "Classifier, attr",
    [
        (GFDLClassifier, "coeff_"),
        (EnsembleGFDLClassifier, "coeffs_"),
    ],
)
def test_batch_partition_invariance(Classifier, attr):
    # Partition-invariance test for partial_fit
    X, y = make_classification(
        n_samples=400,
        n_features=20,
        n_informative=10,
        n_redundant=5,
        n_classes=2,
        random_state=0,
    )
    pf1 = Classifier(seed=0, reg_alpha=0.1)
    pf2 = clone(pf1)

    classes = np.unique(y)
    for i in range(0, len(X), 10):
        pf1.partial_fit(X[i : i + 10], y[i : i + 10], classes=classes)

    cuts = [17, 61, 140]
    starts = [0] + cuts
    ends = cuts + [len(X)]
    for s, e in zip(starts, ends, strict=False):
        pf2.partial_fit(X[s:e], y[s:e], classes=classes)

    assert_allclose(getattr(pf2, attr), getattr(pf1, attr), rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize(
    "Classifier, attr",
    [
        (GFDLClassifier, "coeff_"),
        (EnsembleGFDLClassifier, "coeffs_"),
    ],
)
@pytest.mark.xfail(
    reason="partial_fit diverges from fit for ill-conditioned design matrices",
    strict=True,
)
def test_partial_fit_ill_conditioned(Classifier, attr):
    # For certain activations and weight combinations,
    # the design matrix becomes rank-deficient and the exact
    # solve can diverge from fit()

    X, y = make_classification(
        n_samples=100,
        n_features=10,
        n_informative=4,
        n_classes=5,
        random_state=0,
    )

    ff_model = Classifier(
        hidden_layer_sizes=(50, 50),
        activation="softmax",
        weight_scheme="range",
        seed=0,
        reg_alpha=None,
    )
    pf_model = clone(ff_model)

    ff_model.fit(X, y)

    classes = np.unique(y)
    batch = 10
    for start in range(0, len(X), batch):
        end = min(start + batch, len(X))
        if start == 0:
            pf_model.partial_fit(X[start:end], y[start:end], classes=classes)
        else:
            pf_model.partial_fit(X[start:end], y[start:end])

    # partial_fit() is expected to diverge from fit() given
    # these params
    assert_allclose(
        getattr(pf_model, attr), getattr(ff_model, attr), rtol=1e-3, atol=1e-3
        )


@pytest.mark.parametrize("hidden_layer_sizes", [
    (-1, -1, -1),
    (0, 1, 1),
])
@pytest.mark.parametrize("classifier", [GFDLClassifier, EnsembleGFDLClassifier])
def test_gh_85_classifiers(hidden_layer_sizes, classifier):
    X, y = make_classification(random_state=42)
    clf = classifier(hidden_layer_sizes=hidden_layer_sizes, seed=0)
    with pytest.raises(ValueError, match="must be > 0"):
        clf.fit(X, y)


@pytest.mark.parametrize("hidden_layer_sizes", [3, 100])
@pytest.mark.parametrize("classifier", [GFDLClassifier, EnsembleGFDLClassifier])
def test_gh_136_classifiers(hidden_layer_sizes, classifier):
    # see gh-136
    X, y = make_classification(random_state=42)
    clf = classifier(hidden_layer_sizes=hidden_layer_sizes, seed=0)
    clf.fit(X, y)
    preds = clf.predict(X[:5])
    assert preds.shape == (5,)
    assert clf.hidden_layer_sizes == hidden_layer_sizes


@pytest.mark.parametrize("hidden_layer_sizes", [3, 100])
@pytest.mark.parametrize("classifier", [GFDLClassifier, EnsembleGFDLClassifier])
def test_gh_136_classifiers_partial_fit(hidden_layer_sizes, classifier):
    # see gh-136
    X, y = make_classification(n_samples=60, random_state=42)
    clf = classifier(hidden_layer_sizes=hidden_layer_sizes, seed=0)
    clf.partial_fit(X, y, classes=np.unique(y))
    preds = clf.predict(X[:5])
    assert preds.shape == (5,)
    assert clf.hidden_layer_sizes == hidden_layer_sizes


@skip_if_array_api_compat_not_configured
@pytest.mark.parametrize("estimator", [GFDLClassifier, EnsembleGFDLClassifier])
@pytest.mark.parametrize(
        "reg_alpha, hidden_layer_sizes, activation, weight_scheme, direct_links",
        [
            (2, (10,), "relu", "normal", True),
            (2, (10, 10), "sigmoid", "zeros", True),
            (2, (10,), "softmax", "lecun_normal", True),
            (2, (10,), "tanh", "he_normal", False),
            (None, (10,), "softmin", "glorot_normal", True),
            (None, (10, 10), "log_softmax", "uniform", False),
            (None, (10,), "log_sigmoid", "lecun_uniform", True),
            (2, (10,), "identity", "glorot_uniform", True),
            (2, (10,), "identity", "he_uniform", True),
        ]
)
@pytest.mark.parametrize("n_classes", [2, 5])
@pytest.mark.parametrize(
    "array_namespace, device_name, dtype_name",
    yield_namespace_device_dtype_combinations(),
)
def test_xp_classifier_fit(estimator,
                           hidden_layer_sizes,
                           direct_links,
                           activation,
                           weight_scheme,
                           reg_alpha,
                           n_classes,
                           array_namespace,
                           device_name,
                           dtype_name,
                           ):
    # Custom make_regression()-based NumPy and array API matching
    # This test is closely based on `_check_array_api_core` from sklearn.
    # Here, we have better control of `atol`, `rtol`, and simulating data.
    # https://github.com/scikit-learn/scikit-learn/pull/33215#issuecomment-5953082117.
    xp, device = _array_api_for_tests(array_namespace, device_name, dtype_name)

    atol = _atol_for_type(dtype_name) * 10

    X, y = make_classification(n_samples=500, n_features=20,
        n_informative=5, n_classes=n_classes, random_state=0,
    )
    X = X.astype(dtype_name, copy=False)
    X_xp = xp.asarray(X, device=device)

    kwargs = {
        "reg_alpha": reg_alpha,
        "hidden_layer_sizes": hidden_layer_sizes,
        "activation": activation,
        "weight_scheme": weight_scheme,
        "seed": 0,
    }
    if estimator is GFDLClassifier:
        kwargs["direct_links"] = direct_links
    else:
        kwargs["voting"] = "soft"

    # NumPy .fit
    est = estimator(**kwargs)
    with config_context(array_api_dispatch=False):
        est.fit(X, y)

    # xp (array API) .fit
    est_xp = clone(est)
    with config_context(array_api_dispatch=True):
        est_xp.fit(X_xp, y)

    # Check fitted attributes are close
    array_attributes = {
        key: value for key, value in vars(est).items() if isinstance(value, np.ndarray)
    }
    for attribute_name, attribute_value in array_attributes.items():
        est_xp_attr = getattr(est_xp, attribute_name)
        est_xp_attr_np = move_to(est_xp_attr, xp=np, device="cpu")
        xpx.testing.assert_close(
            attribute_value, est_xp_attr_np,
            err_msg=f"{attribute_name} not the same",
            atol=atol,
        )

    # Check method outputs are close
    methods = [
        "predict",
        "predict_proba",
    ]
    for method_name in methods:
        with config_context(array_api_dispatch=False):
            result = getattr(est, method_name)(X)
        with config_context(array_api_dispatch=True):
            result_xp = getattr(est_xp, method_name)(X_xp)
        result_xp_np = move_to(result_xp, xp=np, device="cpu")
        xpx.testing.assert_close(
            result, result_xp_np,
            err_msg=f"{method_name}() did not the return the same result",
            atol=atol,
        )


@skip_if_array_api_compat_not_configured
@pytest.mark.parametrize("estimator", [GFDLClassifier, EnsembleGFDLClassifier])
@pytest.mark.parametrize("reg_alpha", [None, 2])
@pytest.mark.parametrize("hidden_layer_sizes", [(10,), (10, 10)])
@pytest.mark.parametrize("direct_links", [True, False])
@pytest.mark.parametrize("n_classes", [2, 5])
@pytest.mark.parametrize(
    "array_namespace, device_name, dtype_name",
    yield_namespace_device_dtype_combinations(),
)
def test_xp_classifier_partial_fit(estimator,
                                   hidden_layer_sizes,
                                   reg_alpha,
                                   direct_links,
                                   n_classes,
                                   array_namespace,
                                   device_name,
                                   dtype_name,
                                   ):

    atol = _atol_for_type(dtype_name) * 10
    batch = 2

    xp, device = _array_api_for_tests(array_namespace, device_name, dtype_name)
    X_np, y_np = make_classification(
        n_samples=6, n_features=20, n_informative=5, random_state=0,
        n_classes=n_classes
    )
    X_np = X_np.astype(dtype_name, copy=False)
    X_xp = xp.asarray(X_np, device=device)

    params = {
        "reg_alpha": reg_alpha,
        "hidden_layer_sizes": hidden_layer_sizes,
        "seed": 0,
    }
    if estimator is GFDLClassifier:
        params["direct_links"] = direct_links
    else:
        params["voting"] = "soft"

    predictions = []
    for X, dispatch in [(X_np, False), (X_xp, True)]:
        with config_context(array_api_dispatch=dispatch):
            model = estimator(**params)
            for start in range(0, X.shape[0], batch):
                model.partial_fit(
                    X[start:start + batch, ...], y_np[start:start + batch],
                    classes=np.unique(y_np)
                )
            predictions.extend(
                (move_to(model.predict(X), xp=np, device="cpu"),
                move_to(model.predict_proba(X), xp=np, device="cpu"))
            )

    xpx.testing.assert_close(
        predictions[0], predictions[2],
        err_msg="predict() did not the return the same result",
        atol=atol,
    )
    xpx.testing.assert_close(
        predictions[1], predictions[3],
        err_msg="predict() did not the return the same result",
        atol=atol,
    )
