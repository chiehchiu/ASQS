import numpy as np

from ..builder import PIPELINES

from monai.transforms import RandHistogramShift, RandAdjustContrast, RandKSpaceSpikeNoise
from monai.transforms import SpatialPad


@PIPELINES.register_module()
class RandHistogramShiftM(object):
    """
    Apply random nonlinear transform to the image's intensity histogram.

    Args:
        num_control_points: number of control points governing the nonlinear intensity mapping.
            a smaller number of control points allows for larger intensity shifts. if two values provided, number of
            control points selecting from range (min_value, max_value).
        prob: probability of histogram shift.
    """
    def __init__(self, num_control_points=10, prob=0.1):
        self.shifter = RandHistogramShift(num_control_points=num_control_points, prob=prob)

    def __call__(self, results):
        img = results['img']
        img = self.shifter(img)
        results['img'] = img

        return results


@PIPELINES.register_module()
class RandAdjustContrastM(object):
    """
    Randomly changes image intensity by gamma. Each pixel/voxel intensity is updated as::

        x = ((x - min) / intensity_range) ^ gamma * intensity_range + min

    Args:
        prob: Probability of adjustment.
        gamma: Range of gamma values.
            If single number, value is picked from (0.5, gamma), default is (0.5, 4.5).
    """
    def __init__(self, prob=0.1, gamma=(0.5, 4.5)):
        self.contraster = RandAdjustContrast(prob=prob, gamma=gamma)

    def __call__(self, results):
        img = results['img']
        img = self.contraster(img)
        results['img'] = img

        return results


@PIPELINES.register_module()
class RandKSpaceSpikeNoiseM(object):
    """
    Apply localized spikes in `k`-space at the given locations and intensities.
    Spike (Herringbone) artifact is a type of data acquisition artifact which
    may occur during MRI scans.

    For general information on spike artifacts, please refer to:

    `AAPM/RSNA physics tutorial for residents: fundamental physics of MR imaging
    <https://pubmed.ncbi.nlm.nih.gov/16009826>`_.

    `Body MRI artifacts in clinical practice: A physicist's and radiologist's
    perspective <https://doi.org/10.1002/jmri.24288>`_.

    Args:
        loc: spatial location for the spikes. For
            images with 3D spatial dimensions, the user can provide (C, X, Y, Z)
            to fix which channel C is affected, or (X, Y, Z) to place the same
            spike in all channels. For 2D cases, the user can provide (C, X, Y)
            or (X, Y).
        k_intensity: value for the log-intensity of the
            `k`-space version of the image. If one location is passed to ``loc`` or the
            channel is not specified, then this argument should receive a float. If
            ``loc`` is given a sequence of locations, then this argument should
            receive a sequence of intensities. This value should be tested as it is
            data-dependent. The default values are the 2.5 the mean of the
            log-intensity for each channel.

    Example:
        When working with 4D data, ``KSpaceSpikeNoise(loc = ((3,60,64,32), (64,60,32)), k_intensity = (13,14))``
        will place a spike at `[3, 60, 64, 32]` with `log-intensity = 13`, and
        one spike per channel located respectively at `[: , 64, 60, 32]`
        with `log-intensity = 14`.
    """
    def __init__(self, prob=0.1, intensity_range=None, channel_wise=True, as_tensor_output=True):
        self.noiser = RandKSpaceSpikeNoise(prob=prob,
                                           intensity_range=intensity_range,
                                           channel_wise=channel_wise,
                                           as_tensor_output=as_tensor_output)

    def __call__(self, results):
        img = results['img']
        img = self.noiser(img)
        results['img'] = img

        return results


@PIPELINES.register_module()
class SpatialPadM(object):
    def __init__(self, spatial_size, method='symmetric', mode='constant', **kwargs):
        self.padder = SpatialPad(spatial_size=spatial_size, method=method, mode=mode, **kwargs)

    def __call__(self, results):
        img = results['img'][None]  # input for monai needs the channel dim as its first channel
        outs = self.padder(img)
        out = self.padder.inverse(outs)
        a = 1

