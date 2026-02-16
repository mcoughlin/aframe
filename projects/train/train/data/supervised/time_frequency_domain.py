import torch
from ml4gw.spectral import truncate_inverse_power_spectrum
from ml4gw.transforms import Decimator, SingleQTransform

from train.data.base import Tensor
from train.data.supervised.supervised import SupervisedAframeDataset


class SpectrogramDomainSupervisedAframeDataset(SupervisedAframeDataset):
    def __init__(
        self, q: float, spectrogram_shape: list[int, int], *args, **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.q = q
        self.spectrogram_shape = spectrogram_shape

    def build_transforms(self, *args, **kwargs):
        super().build_transforms(*args, **kwargs)
        self.qtransform = SingleQTransform(
            duration=self.hparams.kernel_length,
            sample_rate=self.hparams.sample_rate,
            q=self.q,
            spectrogram_shape=self.spectrogram_shape,
        )

    def inject(self, X, waveforms=None):
        X, y, psds = super().inject(X, waveforms)
        X = self.whitener(X, psds)
        X = self.qtransform(X)
        return X, y

    def build_val_batches(
        self, background: Tensor, signals: Tensor
    ) -> tuple[Tensor, Tensor]:
        X_bg, X_inj, psds = super().build_val_batches(background, signals)

        # whiten and q transform background
        X_bg = self.whitener(X_bg, psds)
        X_bg = self.qtransform(X_bg)

        # whiten and q transform each view of injections
        X_fg = []
        for inj in X_inj:
            inj = self.whitener(inj, psds)
            X_fg.append(self.qtransform(inj))

        X_fg = torch.stack(X_fg)
        return X_bg, X_fg


class FrequencyDomainSupervisedAframeDataset(SupervisedAframeDataset):
    # TODO: make configurable via CLI
    @property
    def taper_window(self):
        """
        Window used to taper time domain data before FFT
        """
        return torch.hann_window(self.window_size)

    @property
    def window_length(self):
        return self.hparams.kernel_length + self.hparams.fduration

    @property
    def window_size(self):
        return int(self.window_length * self.hparams.sample_rate)

    @property
    def window_scale(self):
        """
        Scale factor to ensure whitened data
        is unit variance mean zero after
        applying the taper window
        """
        df = 1 / self.window_length
        window_scale = 1 / torch.sqrt(
            torch.sum(self.taper_window**2) / len(self.taper_window)
        )
        window_scale *= torch.sqrt(torch.tensor(4 * df))
        return window_scale

    def build_transforms(self, *args, **kwargs):
        super().build_transforms(*args, **kwargs)
        # build tapering window and transfer to device
        window = self.taper_window * self.window_scale
        self.window = window[None][None].to(self.device)

    def whiten(self, X, psd):
        psd = truncate_inverse_power_spectrum(
            psd,
            self.hparams.fduration,
            self.hparams.sample_rate,
            self.hparams.highpass,
            self.hparams.lowpass,
        )
        X = X - X.mean(-1, keepdim=True)
        X = X * self.window
        freqs = torch.fft.rfftfreq(
            X.shape[-1], 1 / self.hparams.sample_rate, device=self.device
        )
        mask = freqs > self.hparams.highpass
        mask *= freqs < self.hparams.lowpass
        X = torch.fft.rfft(X, dim=-1) / self.hparams.sample_rate
        X /= torch.sqrt(psd)
        X = X[..., mask]
        return X

    def build_val_batches(self, *args, **kwargs):
        X_bg, X_inj, psds = super().build_val_batches(*args, **kwargs)

        # fft whiten and bandpass in frequency domain
        X_bg = self.whiten(X_bg, psds)
        X_inj = self.whiten(X_inj, psds)

        X_bg = torch.cat([X_bg.real, X_bg.imag], dim=-2)
        X_inj = torch.cat([X_inj.real, X_inj.imag], dim=-2)

        return X_bg, X_inj

    def inject(self, X, waveforms=None):
        X, y, psds = super().inject(X, waveforms)

        # fft whiten and bandpass in frequency domain
        X = self.whiten(X, psds)

        # split into real and imaginary parts
        X = torch.cat([X.real, X.imag], dim=1)
        return X, y


class TimeSpectrogramDomainSupervisedAframeDataset(SupervisedAframeDataset):
    """
    A derived class of BaseAframeDataset and SupervisedAframeDataset which
    decimates the strain and transforms it into separate timeseries and
    spectrogram for loading data to train Aframe models.

    Args:
        schedule:
            The schedule specifies which segments of the input to keep and
            at what sampling rate. Each row of the schedule has the form:
            [start_time, end_time, target_sample_rate].
        split:
            If `True`, then return a list of decimated segments based on the
            schedule input. If `False`, then return a concatenated single
            continuous output tensor.
        q:
            The Q value to use for the Q transform.
        spectrogram_shape:
            The shape of the interpolated spectrogram, specified as
            ``(num_f_bins, num_t_bins)``. Because the
            frequency spacing of the Q-tiles is in log-space, the
            frequency interpolation is log-spaced as well.
    """

    def __init__(
        self,
        schedule: list[list[int]],
        split: bool,
        q: float,
        spectrogram_shape: list[int, int],
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.schedule = torch.tensor(schedule, dtype=torch.int)

        if self.schedule.shape[0] < 2:
            raise ValueError(
                "TimeSpectrogramDomainSupervisedAframeDataset requires "
                "at least 2 schedule views, but got "
                f"{self.schedule.shape[0]}."
            )

        self.split = split
        self.q = q
        self.spectrogram_shape = spectrogram_shape

    def build_transforms(self, *args, **kwargs):
        super().build_transforms(*args, **kwargs)

        self.decimator = Decimator(
            sample_rate=self.hparams.sample_rate,
            schedule=self.schedule,
            split=self.split,
        )

        # Build a Q-transform for each segment except the last one
        # (the last segment stays as raw timeseries)
        self.num_spec_segments = self.schedule.shape[0] - 1
        self.qtransforms = torch.nn.ModuleList()
        for i in range(self.num_spec_segments):
            duration = (
                self.schedule[i, 1].item() - self.schedule[i, 0].item()
            )
            sample_rate = self.schedule[i, 2].item()
            self.qtransforms.append(
                SingleQTransform(
                    duration=duration,
                    sample_rate=sample_rate,
                    q=self.q,
                    spectrogram_shape=self.spectrogram_shape,
                )
            )

    def build_val_batches(self, background, signals):
        X_bg, X_inj, psds = super().build_val_batches(background, signals)

        # whiten each view of backgrounds and injections
        X_bg = self.whitener(X_bg, psds)
        X_fg = []
        for inj in X_inj:
            inj = self.whitener(inj, psds)
            X_fg.append(inj)
        X_fg = torch.stack(X_fg)

        # decimate and q transform backgrounds and injections
        if self.decimator is not None:
            X_bg = self.decimator(X_bg)
            X_fg = self.decimator(X_fg)

        # Convert all segments except the last to spectrograms
        X_bg_specs = []
        X_fg_specs = []
        for i in range(self.num_spec_segments):
            X_bg_specs.append(self.qtransforms[i](X_bg[i]))
            fg_spec = []
            for v in range(X_fg[i].shape[0]):
                fg_spec.append(self.qtransforms[i](X_fg[i][v]))
            X_fg_specs.append(torch.stack(fg_spec))

        # Last segment stays as timeseries
        ts_idx = self.num_spec_segments
        return (X_bg[ts_idx], *X_bg_specs), (X_fg[ts_idx], *X_fg_specs)

    def inject(self, X, waveforms=None):
        X, y, psds = super().inject(X, waveforms)
        X = self.whitener(X, psds)
        if self.decimator is not None:
            X = self.decimator(X)

        # Convert all segments except the last to spectrograms
        X_specs = []
        for i in range(self.num_spec_segments):
            X_specs.append(self.qtransforms[i](X[i]))

        # Last segment stays as timeseries
        ts_idx = self.num_spec_segments
        return (X[ts_idx], *X_specs), y


class DecimatedTimeDomainSupervisedAframeDataset(SupervisedAframeDataset):
    """
    Dataset that decimates whitened strain into multiple time-domain
    segments at different sample rates using ml4gw's Decimator.

    This is designed for long-duration signals like BNS inspirals
    where early inspiral (low frequency) can be represented at lower
    sample rates while late inspiral/merger requires full sample rate.

    Each segment is returned as a separate tensor, suitable for
    multi-branch architectures like SupervisedDecimatedResNet.

    Args:
        schedule:
            Decimation schedule as list of [start_time, end_time,
            target_sample_rate]. E.g. [[0,32,128],[32,56,256],
            [56,60,512],[60,64,2048]].
    """

    def __init__(
        self,
        schedule: list[list[int]],
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.schedule = torch.tensor(schedule, dtype=torch.int)

        if self.schedule.shape[0] < 2:
            raise ValueError(
                "DecimatedTimeDomainSupervisedAframeDataset requires "
                "at least 2 schedule segments, but got "
                f"{self.schedule.shape[0]}."
            )

    def build_transforms(self, *args, **kwargs):
        super().build_transforms(*args, **kwargs)
        self.decimator = Decimator(
            sample_rate=self.hparams.sample_rate,
            schedule=self.schedule,
            split=True,
        )

    def build_val_batches(self, background, signals):
        X_bg, X_inj, psds = super().build_val_batches(background, signals)

        # whiten backgrounds and injections
        X_bg = self.whitener(X_bg, psds)
        X_fg = []
        for inj in X_inj:
            inj = self.whitener(inj, psds)
            X_fg.append(inj)
        X_fg = torch.stack(X_fg)

        # decimate into segments
        X_bg = self.decimator(X_bg)
        X_fg = self.decimator(X_fg)

        # return as tuples of segments
        return tuple(X_bg), tuple(X_fg)

    def inject(self, X, waveforms=None):
        X, y, psds = super().inject(X, waveforms)
        X = self.whitener(X, psds)
        X = self.decimator(X)
        return tuple(X), y
