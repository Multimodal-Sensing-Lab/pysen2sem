"""Heart rate from the strongest lobes of a spectrum and the previous estimates.

The plain estimate of a window is the highest peak of its spectrum. When the pulse is
weak, another peak (motion, a harmonic, noise) can be higher for one window, and the
heart rate series jumps. The selection of this module compares up to three lobes of the
spectrum with the previous estimates of the same recording and limits how far a new
estimate can move.

It is a port of the heart rate estimation of the evaluation code of Face2PPG (Alvarez
Casado and Bordallo Lopez, IEEE Journal of Biomedical and Health Informatics 27(11),
2023). The rules and their constants are those of that code. They were set by hand.

The estimate of a window depends on the windows before it. It is smoother than the
plain peak, it reacts more slowly to a real change of the heart rate, and it can stay
on a wrong value. The plain peak stays the default of
[`bvp_to_hr`][pysen2sem.signals.bvp_to_hr].
"""
import numpy as np

__all__ = ["spectral_lobes", "select_lobe"]

# Share of the strongest lobe that the power of another lobe may differ by to count as
# a candidate: one fifth with a history, one third for the first window.
_POWER_SHARE = 5.0
_POWER_SHARE_FIRST = 3.0

# Tolerance around the mean of the previous estimates, as (upper limit of the range in
# bpm, share above, share below). The last entry is used outside all ranges. The tables
# with open ranges leave out the limits themselves, which then take the last entry.
_OPEN, _CLOSED = "open", "closed"
_ACCEPT_SEVERAL = (_OPEN, ((55, 0.4, 0.2), (80, 0.2, 0.3), (100, 0.3, 0.3), (120, 0.25, 0.25),
                           (140, 0.2, 0.2), (180, 0.2, 0.25), (210, 0.1, 0.3)), (0.05, 0.1))
_LIMIT_SEVERAL = (_CLOSED, ((60, 0.25, 0.15), (80, 0.15, 0.15), (100, 0.15, 0.15),
                            (140, 0.15, 0.15), (180, 0.1, 0.25), (210, 0.1, 0.15)), (0.1, 0.2))
_ACCEPT_SINGLE = (_OPEN, ((55, 0.2, 0.2), (80, 0.3, 0.3), (100, 0.25, 0.25), (120, 0.2, 0.2),
                          (140, 0.2, 0.2), (180, 0.2, 0.25), (210, 0.1, 0.3)), (0.05, 0.1))
_LIMIT_SINGLE = (_CLOSED, ((60, 0.2, 0.1), (80, 0.08, 0.08), (100, 0.1, 0.1), (140, 0.1, 0.1),
                           (180, 0.1, 0.2), (210, 0.1, 0.15)), (0.1, 0.2))


def _limits(mean, table):
    """Lowest and highest accepted heart rate around ``mean`` for one tolerance table."""
    kind, ranges, outside = table
    above, below = outside
    lower = None
    for upper, up, down in ranges:
        if kind == _OPEN:
            inside = mean < upper if lower is None else lower < mean < upper
        else:
            inside = mean < upper if lower is None else lower <= mean < upper
        if inside:
            above, below = up, down
            break
        # The original rules test 100 to 120 and then 100 to 140, so the range that
        # follows 120 starts at 100 again.
        lower = 100 if (kind == _OPEN and upper == 120) else upper
    return mean - mean * below, mean + mean * above


def _is_harmonic(candidate, mean):
    """Whether ``candidate`` is near half or near twice the mean of the history."""
    low, high = candidate - candidate * 0.1, candidate + candidate * 0.1
    return (candidate < mean and low < mean / 2 < high) or (candidate > mean and low < mean * 2 < high)


def spectral_lobes(power):
    """Lobes of a power spectrum, strongest first.

    A lobe is a run of rising power followed by a run of falling power. The slope is
    the central difference of the spectrum, and the position of a lobe is the bin with
    the highest power among the bins of its rising run. For a spectrum that is sampled
    finely, as the zero-padded spectrum of
    [`bvp_to_hr`][pysen2sem.signals.bvp_to_hr], this is the peak of the lobe or the bin
    next to it.

    Args:
        power (np.ndarray): Power of the bins inside the heart rate band, 1-D.

    Returns:
        list[int]: Bin index of each lobe, ordered from the strongest lobe to the
            weakest. Empty when the spectrum has no rising run.
    """
    power = np.asarray(power, dtype=float).ravel()
    if power.size < 2:
        return []
    slope = np.gradient(power)
    lobes, i, count = [], 0, len(power)
    while i < count:
        best = None
        while i < count and slope[i] >= 0:
            if best is None or power[i] > power[best]:
                best = i
            i += 1
        if best is not None and power[best] > 0:
            lobes.append(best)
        while i < count and slope[i] < 0:
            i += 1
    return sorted(lobes, key=lambda index: -power[index])


def select_lobe(previous, frequencies, powers, history=5):
    """Choose the heart rate of a window among the strongest lobes of its spectrum.

    Without previous estimates, the result is the mean frequency of the lobes whose
    power is within one third of the strongest lobe.

    With previous estimates, the lobes whose power is within one fifth of the strongest
    lobe are the candidates, and the mean of the previous estimates is the expected
    heart rate. The strongest lobe is accepted when it lies inside a tolerance around
    the expected heart rate. The tolerance depends on the heart rate, between 5 % and
    40 %. A lobe outside the tolerance moves the expected heart rate only partly, more
    when a candidate lies near half or twice the expected value. When the lobe is still
    outside the tolerance after this update, the result is the updated expected heart
    rate, so the estimate moves toward the lobe over several windows. A second
    candidate, when there is one, takes one fifth of the weight of an accepted lobe.

    Args:
        previous (Sequence[float]): Estimates of the earlier windows of the recording
            in bpm, oldest first. Empty for the first window.
        frequencies (Sequence[float]): Frequency of each lobe in bpm.
        powers (Sequence[float]): Power of each lobe, same length.
        history (int, optional): Number of previous estimates in the expected heart
            rate. With more than ``history`` estimates, the newest one is left out, as
            in the original code. Defaults to ``5``.

    Returns:
        float: Heart rate of the window in bpm.

    Raises:
        ValueError: If ``frequencies`` is empty or its length differs from ``powers``.

    Example:
        ```python
        from pysen2sem.signals import select_lobe
        select_lobe([71.0, 72.0, 72.5], frequencies=[140.0, 73.0], powers=[1.0, 0.9])
        ```
    """
    frequencies = np.asarray(frequencies, dtype=float).ravel()
    powers = np.asarray(powers, dtype=float).ravel()
    if frequencies.size == 0 or frequencies.size != powers.size:
        raise ValueError("frequencies and powers need the same length, with at least one lobe")
    order = np.argsort(-powers, kind="stable")
    frequencies, powers = frequencies[order], powers[order]
    reference = powers[0]
    difference = np.abs(reference - powers)

    previous = np.asarray(previous, dtype=float).ravel()
    if previous.size == 0:
        return float(np.mean(frequencies[difference < reference / _POWER_SHARE_FIRST]))

    mean = np.mean(previous[-history:-1]) if previous.size > history else np.mean(previous)
    candidates = frequencies[difference < reference / _POWER_SHARE]
    if candidates.size == 0:
        # The strongest lobe has no power. The caller normally handles a flat spectrum.
        return float(previous[-1])
    main = candidates[0]

    if candidates.size > 1:
        second = candidates[1]
        low, high = _limits(mean, _ACCEPT_SEVERAL)
        if low < main < high:
            mean = mean * 0.4 + main * 0.5 + second * 0.1
        elif _is_harmonic(second, mean):
            mean = mean * 0.4 + main * 0.2 + second * 0.4
        else:
            mean = mean * 0.6 + main * 0.3 + second * 0.1
        low, high = _limits(mean, _LIMIT_SEVERAL)
        if main > high or main < low:
            return float(mean)
        return float(main * 0.8 + second * 0.2)

    mean = mean * 0.7 + main * 0.3
    low, high = _limits(mean, _ACCEPT_SINGLE)
    if low < main < high:
        mean = mean * 0.7 + main * 0.3
    elif _is_harmonic(main, mean):
        mean = mean * 0.5 + main * 0.5
    else:
        mean = mean * 0.9 + main * 0.1
    low, high = _limits(mean, _LIMIT_SINGLE)
    if main > high or main < low:
        return float(mean)
    return float(main)
