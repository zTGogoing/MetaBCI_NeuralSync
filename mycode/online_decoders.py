# -*- coding: utf-8 -*-
"""Small online EEG decoding adapters for MetaBCI demos.

The control workflow owns timing, trigger gating, and ring buffers. This module
only owns EEG preprocessing and one-window prediction.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
from scipy import signal


FrequencyPair = Optional[Tuple[float, float]]


@dataclass
class PreprocessConfig:
    """Configuration for one-window EEG preprocessing."""

    srate: float
    bandpass: FrequencyPair = (4.0, 40.0)
    notch: FrequencyPair = None
    filter_order: int = 4
    demean: bool = False
    standardize: bool = False


@dataclass
class Prediction:
    """Normalized prediction result returned to brainflow demos."""

    label: Optional[int] = None
    score: Optional[float] = None
    features: Optional[Dict[str, Any]] = None
    meta: Optional[Dict[str, Any]] = None

    def to_dict(self):
        data = {"label": None if self.label is None else int(self.label)}
        if self.score is not None:
            data["score"] = float(self.score)
        if self.features is not None:
            data["features"] = _json_ready(self.features)
        if self.meta is not None:
            data["meta"] = _json_ready(self.meta)
        return data


def _json_ready(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    return value


def _as_frequency_pair(value: Any) -> FrequencyPair:
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if text == "" or text.lower() in ("none", "off", "false"):
            return None
        parts = [float(item.strip()) for item in text.split(",") if item.strip()]
    else:
        parts = [float(item) for item in value]
    if len(parts) != 2:
        raise ValueError("frequency pair must contain two numbers")
    low, high = parts
    if low <= 0 or high <= low:
        raise ValueError("frequency pair must satisfy 0 < low < high")
    return (low, high)


class EEGPreprocessor:
    """Preprocess a single EEG window shaped as channels x samples."""

    def __init__(self, config: PreprocessConfig):
        self.config = config

    def transform(self, window):
        x = np.asarray(window, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError("EEG window must be shaped as channels x samples")
        x = x.copy()

        if self.config.demean:
            x -= np.mean(x, axis=1, keepdims=True)

        if self.config.notch is not None:
            x = self._filter(x, self.config.notch, btype="bandstop")

        if self.config.bandpass is not None:
            x = self._filter(x, self.config.bandpass, btype="bandpass")

        if self.config.standardize:
            std = np.std(x, axis=1, keepdims=True)
            x /= np.maximum(std, 1e-12)
        return x

    def _filter(self, x, freq_pair, btype):
        low, high = _as_frequency_pair(freq_pair)
        srate = float(self.config.srate)
        nyquist = srate / 2.0
        if high >= nyquist:
            raise ValueError(
                "{} high cutoff {:.3f} must be lower than Nyquist {:.3f}".format(
                    btype, high, nyquist
                )
            )

        sos = signal.butter(
            int(self.config.filter_order),
            [low, high],
            btype=btype,
            fs=srate,
            output="sos",
        )
        try:
            return signal.sosfiltfilt(sos, x, axis=1)
        except ValueError:
            return signal.sosfilt(sos, x, axis=1)


class BaseOnlineDecoder:
    """Base interface for one-window EEG decoders."""

    name = "base"

    def predict(self, window) -> Prediction:
        raise NotImplementedError


class BandpowerMIDecoder(BaseOnlineDecoder):
    """Simple MI decoder based on log-variance/bandpower features.

    Without fitting, it returns features and ``label=None``. After ``fit(X, y)``,
    it uses a lightweight sklearn logistic-regression classifier.
    """

    name = "bandpower_mi"

    def __init__(self, preprocessor: EEGPreprocessor, channel_names: Optional[Sequence[str]] = None):
        self.preprocessor = preprocessor
        self.channel_names = list(channel_names or [])
        self.estimator = None

    def fit(self, X, y):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        features = np.asarray([self._feature_vector(trial) for trial in X], dtype=np.float64)
        self.estimator = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000),
        )
        self.estimator.fit(features, np.asarray(y))
        return self

    def predict(self, window) -> Prediction:
        features = self._feature_vector(window)
        feature_info = self._feature_info(features)
        if self.estimator is None:
            return Prediction(
                label=None,
                features=feature_info,
                meta={"decoder": self.name, "status": "not_fitted"},
            )

        x = features.reshape(1, -1)
        label = self.estimator.predict(x)[0]
        score = None
        if hasattr(self.estimator, "predict_proba"):
            score = float(np.max(self.estimator.predict_proba(x)[0]))
        return Prediction(
            label=int(label),
            score=score,
            features=feature_info,
            meta={"decoder": self.name},
        )

    def _feature_vector(self, window):
        x = self.preprocessor.transform(window)
        return np.log(np.maximum(np.var(x, axis=1), 1e-12))

    def _feature_info(self, features):
        names = self.channel_names or ["CH{}".format(index) for index in range(len(features))]
        return {
            "logvar": {
                names[index]: float(features[index])
                for index in range(min(len(names), len(features)))
            },
            "mean_logvar": float(np.mean(features)),
        }


class CspLdaMIDecoder(BaseOnlineDecoder):
    """MI decoder using MetaBCI brainda CSP and sklearn LDA."""

    name = "csp_lda"

    def __init__(
        self,
        preprocessor: EEGPreprocessor,
        n_components: int = 2,
        estimator=None,
    ):
        self.preprocessor = preprocessor
        self.n_components = int(n_components)
        self.estimator = estimator

    def fit(self, X, y):
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        from sklearn.pipeline import make_pipeline

        from metabci.brainda.algorithms.decomposition.csp import CSP

        Xp = np.asarray([self.preprocessor.transform(trial) for trial in X], dtype=np.float64)
        self.estimator = make_pipeline(
            CSP(n_components=self.n_components),
            LinearDiscriminantAnalysis(),
        )
        self.estimator.fit(Xp, np.asarray(y))
        return self

    def predict(self, window) -> Prediction:
        if self.estimator is None:
            return Prediction(
                label=None,
                meta={"decoder": self.name, "status": "not_fitted"},
            )

        x = self.preprocessor.transform(window)[np.newaxis, :, :]
        label = self.estimator.predict(x)[0]
        score = None
        if hasattr(self.estimator, "predict_proba"):
            score = float(np.max(self.estimator.predict_proba(x)[0]))
        return Prediction(label=int(label), score=score, meta={"decoder": self.name})


class JoblibEEGDecoder(BaseOnlineDecoder):
    """Adapter for a trained joblib model, old offline package, or new MetaNet meta."""

    name = "joblib"

    def __init__(self, model_path, preprocessor: EEGPreprocessor):
        import joblib

        self.model_path = str(Path(model_path))
        self.preprocessor = preprocessor
        self.model = joblib.load(self.model_path)

        # New safe-save MetaNet artifact support.
        self.metanet_model = None
        self.metanet_meta = {}
        self.metanet_params_path = None

        if self._is_new_metanet_meta(self.model):
            self._load_new_metanet_artifact(self.model)

    def _is_new_metanet_meta(self, package):
        if not isinstance(package, dict):
            return False
        required = {"model_name", "n_channels", "n_samples", "channels"}
        has_params = any(
            key in package
            for key in ("selected_params_path", "params_path", "final_params_path", "best_params_path")
        )
        return required.issubset(set(package.keys())) and has_params

    def _resolve_params_path(self, package):
        path_text = (
            package.get("selected_params_path")
            or package.get("params_path")
            or package.get("best_params_path")
            or package.get("final_params_path")
        )
        if not path_text:
            raise RuntimeError("MetaNet meta has no params path: {}".format(self.model_path))

        params_path = Path(path_text)
        model_meta_path = Path(self.model_path)
        if not params_path.is_absolute():
            params_path = model_meta_path.parent / params_path
        if not params_path.exists():
            raise FileNotFoundError("MetaNet params file not found: {}".format(params_path))
        return params_path

    def _load_new_metanet_artifact(self, package):
        from metaNet import MetaNet

        params_path = self._resolve_params_path(package)

        n_channels = int(package["n_channels"])
        n_samples = int(package["n_samples"])
        n_classes = int(package["n_classes"])

        model = MetaNet(n_channels, n_samples, n_classes)
        model.initialize()
        model.load_params(f_params=str(params_path))
        model.module_.eval()

        self.metanet_model = model
        self.metanet_meta = dict(package)
        self.metanet_params_path = params_path

    def _notch_filter_scalar(self, x, notch_hz, srate):
        try:
            notch_hz = float(notch_hz)
        except (TypeError, ValueError):
            return x
        if notch_hz <= 0 or srate <= 2.0 * notch_hz:
            return x

        high = self.metanet_meta.get("bandpass_high", None)
        try:
            if high is not None and float(high) < notch_hz:
                return x
        except Exception:
            pass

        b, a = signal.iirnotch(w0=notch_hz, Q=30.0, fs=srate)
        try:
            return signal.filtfilt(b, a, x, axis=-1)
        except ValueError:
            return signal.lfilter(b, a, x, axis=-1)

    def _bandpass_filter_from_meta(self, x, srate):
        low = self.metanet_meta.get("bandpass_low", None)
        high = self.metanet_meta.get("bandpass_high", None)
        if low is None or high is None:
            return x

        low = float(low)
        high = float(high)
        if low <= 0 or high <= low or high >= srate / 2.0:
            return x

        sos = signal.butter(4, [low, high], btype="bandpass", fs=srate, output="sos")
        try:
            return signal.sosfiltfilt(sos, x, axis=-1)
        except ValueError:
            return signal.sosfilt(sos, x, axis=-1)

    def _predict_new_metanet_artifact(self, window):
        x = np.asarray(window, dtype=np.float64)
        if x.ndim != 2:
            raise ValueError("EEG window must be shaped as channels x samples")

        expected_channels = int(self.metanet_meta["n_channels"])
        if x.shape[0] != expected_channels:
            raise RuntimeError(
                "MetaNet channel count mismatch: expected {}, got {}".format(
                    expected_channels,
                    x.shape[0],
                )
            )

        raw_srate = float(self.preprocessor.config.srate)

        # Match the offline pipeline as closely as possible:
        # notch -> bandpass -> resample. Do not per-window z-score here.
        notch_hz = self.metanet_meta.get("notch_hz", None)
        if notch_hz not in (None, "", "None"):
            x = self._notch_filter_scalar(x, notch_hz, raw_srate)

        x = self._bandpass_filter_from_meta(x, raw_srate)

        target_samples = int(self.metanet_meta["n_samples"])
        if x.shape[-1] != target_samples:
            x = signal.resample(x, target_samples, axis=-1)

        labels = self.metanet_model.predict(x[np.newaxis, :, :].astype(np.float32))
        label = int(np.asarray(labels).ravel()[0])

        return Prediction(
            label=label,
            score=None,
            meta={
                "decoder": self.name,
                "mode": "new_metanet_artifact",
                "model_path": self.model_path,
                "params_path": str(self.metanet_params_path),
                "selected_weight_choice": self.metanet_meta.get("selected_weight_choice"),
            },
        )

    def predict(self, window) -> Prediction:
        if self.metanet_model is not None:
            return self._predict_new_metanet_artifact(window)

        if self._is_online_decoder_model(self.model):
            raw = self.model.predict(window)
            return self._to_prediction(raw)

        x = self.preprocessor.transform(window)
        x = x.astype(np.float32, copy=False)
        if hasattr(self.model, "predict"):
            try:
                raw = self.model.predict(x[np.newaxis, :, :])
            except Exception:
                raw = self.model.predict(x.reshape(1, -1))
        else:
            raw = self.model(x)

        prediction = self._to_prediction(raw)
        if prediction is not None:
            return prediction

        label = np.asarray(raw).ravel()[0]
        score = None
        if hasattr(self.model, "predict_proba"):
            try:
                score = float(np.max(self.model.predict_proba(x[np.newaxis, :, :])[0]))
            except Exception:
                score = float(np.max(self.model.predict_proba(x.reshape(1, -1))[0]))
        return Prediction(
            label=int(label),
            score=score,
            meta={"decoder": self.name, "model_path": self.model_path},
        )

    def _to_prediction(self, raw):
        if isinstance(raw, Prediction):
            data = raw.to_dict()
            meta = dict(data.get("meta") or {})
            meta.setdefault("loaded_by", self.name)
            meta.setdefault("model_path", self.model_path)
            return Prediction(
                label=data.get("label"),
                score=data.get("score"),
                features=data.get("features"),
                meta=meta,
            )
        if hasattr(raw, "to_dict"):
            data = raw.to_dict()
            meta = dict(data.get("meta") or {})
            meta.setdefault("loaded_by", self.name)
            meta.setdefault("model_path", self.model_path)
            return Prediction(
                label=data.get("label"),
                score=data.get("score"),
                features=data.get("features"),
                meta=meta,
            )
        if isinstance(raw, dict):
            meta = dict(raw.get("meta") or {})
            meta.setdefault("decoder", self.name)
            meta.setdefault("model_path", self.model_path)
            return Prediction(
                label=raw.get("label"),
                score=raw.get("score"),
                features=raw.get("features"),
                meta=meta,
            )
        return None

    def _is_online_decoder_model(self, model):
        if isinstance(model, BaseOnlineDecoder):
            return True
        module_name = getattr(model.__class__, "__module__", "")
        class_name = getattr(model.__class__, "__name__", "")
        if module_name.endswith("online.decoders") and class_name.endswith("Decoder"):
            return True
        return hasattr(model, "preprocessor") and hasattr(model, "predict")


def build_online_decoder(
    kind: str,
    srate: float,
    channel_names: Optional[Sequence[str]] = None,
    model_path: Optional[str] = None,
    bandpass: FrequencyPair = (8.0, 30.0),
    notch: FrequencyPair = None,
    filter_order: int = 4,
):
    """Create a one-window decoder for online demos."""

    preprocessor = EEGPreprocessor(
        PreprocessConfig(
            srate=float(srate),
            bandpass=_as_frequency_pair(bandpass),
            notch=_as_frequency_pair(notch),
            filter_order=int(filter_order),
        )
    )
    kind = (kind or "bandpower_mi").lower()

    if kind == "bandpower_mi":
        return BandpowerMIDecoder(preprocessor, channel_names=channel_names)
    if kind == "csp_lda":
        return CspLdaMIDecoder(preprocessor)
    if kind == "joblib":
        if not model_path:
            raise ValueError("--model-path is required when --decoder-kind joblib")
        return JoblibEEGDecoder(model_path=model_path, preprocessor=preprocessor)

    raise ValueError("unknown decoder kind: {}".format(kind))
