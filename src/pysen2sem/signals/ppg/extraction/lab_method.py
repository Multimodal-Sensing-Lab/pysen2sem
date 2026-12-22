import numpy as np

# sRGB (D65) to CIE XYZ, and the D65 reference white.
_RGB_TO_XYZ = np.array([[0.4124, 0.3576, 0.1805],
                        [0.2126, 0.7152, 0.0722],
                        [0.0193, 0.1192, 0.9505]])
_WHITE = np.array([0.95047, 1.0, 1.08883])


class LAB:
    """CIE L*a*b* blood-volume-pulse extractor: the a* chroma channel.

    The RGB trace is converted to the CIE L*a*b* color space, which separates lightness
    (L*) from chroma (a*, b*), and the a* channel (green to red) is taken as the pulse.
    Motion changes mostly the lightness, so the chroma channel is less sensitive to it
    than the green channel. Proposed by Yang, Y., Liu, C., Yu, H., Shao, D., Tsow, F. and
    Tao, N., "Motion robust remote photoplethysmography in CIELab color space", Journal
    of Biomedical Optics 21(11), 2016, and evaluated as one of the ten methods of the
    Face2PPG paper.

    The conversion is the standard one for sRGB with the D65 white point, applied to the
    mean color of each frame.

    Attributes:
        method_name (str): Method identifier, ``"LAB"``.
        frameRate (float): Sampling rate (frames per second) of the input trace.

    Example:
        ```python
        from pysen2sem.signals import LAB
        bvp = LAB(fps=30).apply(rgb_trace)   # rgb_trace: (3, N) rows R, G, B, 0 to 255
        ```

    See Also:
        [`POS`][pysen2sem.signals.POS], [`CHROM`][pysen2sem.signals.CHROM],
        [`LGI`][pysen2sem.signals.LGI], [`OMIT`][pysen2sem.signals.OMIT],
        [`GREEN`][pysen2sem.signals.GREEN]: other rPPG extraction methods.
    """
    method_name = 'LAB'

    def __init__(self, fps=30):
        """Initialize the LAB extractor.

        Args:
            fps (float, optional): Frame rate of the RGB trace in Hz. Stored on the
                instance. It is not used by :meth:`apply`. Defaults to ``30``.
        """
        self.frameRate = fps

    def apply(self, signal):
        """Extract the BVP signal from an RGB skin trace.

        Args:
            signal (np.ndarray): RGB skin color trace of shape ``(3, N)`` with rows
                ordered R, G, B, in the 8-bit range (0 to 255), and ``N`` time samples.

        Returns:
            np.ndarray: The a* channel of the trace as a 1-D signal of length ``N``.
        """
        rgb = np.clip(np.asarray(signal, dtype=float) / 255.0, 0.0, None)
        linear = np.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
        xyz = (_RGB_TO_XYZ @ linear) / _WHITE[:, None]
        f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
        return 500.0 * (f[0] - f[1])
