import numpy as np


class GREEN:
    """Green channel blood-volume-pulse extractor.

    The simplest rPPG method: the pulse is taken from the green channel alone, where
    the absorption of hemoglobin is strongest. Introduced by Verkruysse, W.,
    Svaasand, L. O. and Nelson, J. S., "Remote plethysmographic imaging using ambient
    light", Optics Express 16(26), 2008. It has no defense against motion or changes
    of illumination, and it is the baseline of the other methods.

    Attributes:
        method_name (str): Method identifier, ``"GREEN"``.
        frameRate (float): Sampling rate (frames per second) of the input trace.

    Example:
        ```python
        from pysen2sem.signals import GREEN
        bvp = GREEN(fps=30).apply(rgb_trace)   # rgb_trace: (3, N) rows R, G, B
        ```

    See Also:
        [`POS`][pysen2sem.signals.POS], [`CHROM`][pysen2sem.signals.CHROM],
        [`LGI`][pysen2sem.signals.LGI], [`OMIT`][pysen2sem.signals.OMIT],
        [`LAB`][pysen2sem.signals.LAB]: other rPPG extraction methods.
    """
    method_name = 'GREEN'

    def __init__(self, fps=30):
        """Initialize the GREEN extractor.

        Args:
            fps (float, optional): Frame rate of the RGB trace in Hz. Stored on the
                instance. It is not used by :meth:`apply`. Defaults to ``30``.
        """
        self.frameRate = fps

    def apply(self, signal):
        """Extract the BVP signal from an RGB skin trace.

        Args:
            signal (np.ndarray): RGB skin color trace of shape ``(3, N)`` with rows
                ordered R, G, B and ``N`` time samples.

        Returns:
            np.ndarray: The green row of the trace as a 1-D signal of length ``N``.
        """
        return np.array(np.asarray(signal, dtype=float)[1, :])
