# rPPG / Heart Rate

Remote photoplethysmography: recover a blood-volume-pulse (BVP) signal and heart rate
from an RGB skin trace. The six extraction methods take an RGB trace of shape
`(3, N)` (rows R, G, B). `HeartRateEstimator` is the high-level, streaming entry point;
`FaceSkinExtractor` produces the skin ROI. `Face2PPG` is the offline pipeline for a whole
recording. See the [Signals guide](../../guides/signals.md) and the
[rPPG validation](../../validation/rppg-heart-rate.md).

## HeartRateEstimator

::: pysen2sem.signals.HeartRateEstimator

## Face2PPG (offline pipeline)

The pipeline of the Face2PPG paper with a geometrically normalized face. It reads a whole
recording and returns the color trace, the pulse signal and the heart rate per window.

::: pysen2sem.signals.Face2PPG

::: pysen2sem.signals.Face2PPGResult

::: pysen2sem.signals.rgb_to_bvp

::: pysen2sem.signals.rgb_to_hr

## Trained network

A runner for the network of Contrast-Phys and its input. The project does not distribute
weights for it yet.

::: pysen2sem.signals.ContrastPhys

::: pysen2sem.signals.face_oval_crop

## Face normalization

::: pysen2sem.signals.FaceNormalizer

::: pysen2sem.signals.face_color_means

::: pysen2sem.signals.landmarks68_from_mesh

::: pysen2sem.signals.extend_landmarks

## Extraction methods

::: pysen2sem.signals.POS

::: pysen2sem.signals.CHROM

::: pysen2sem.signals.LGI

::: pysen2sem.signals.OMIT

::: pysen2sem.signals.GREEN

::: pysen2sem.signals.LAB

## Skin extraction

::: pysen2sem.signals.FaceSkinExtractor

::: pysen2sem.signals.FaceParsing

## Heart-rate metrics

::: pysen2sem.signals.bvp_to_hr

::: pysen2sem.signals.bvp_snr

::: pysen2sem.signals.hr_errors

::: pysen2sem.signals.benchmark_rppg_methods

::: pysen2sem.signals.select_lobe

::: pysen2sem.signals.spectral_lobes

## RR intervals & artefact correction

Turn the blood-volume pulse into an RR-interval (inter-beat) series and clean it with
the Lipponen &amp; Tarvainen (2019) beat classifier before HRV analysis.

::: pysen2sem.signals.detect_pulse_peaks

::: pysen2sem.signals.bvp_to_rri

::: pysen2sem.signals.find_rr_artifacts

::: pysen2sem.signals.correct_rr_artifacts

## Heart-rate variability (HRV)

Time-, frequency- and non-linear-domain HRV indices (Task Force 1996; Brennan 2001;
Richman &amp; Moorman 2000), validated against closed-form references (and NeuroKit2 when
it is installed) in the test suite.

::: pysen2sem.signals.compute_hrv

::: pysen2sem.signals.hrv_time

::: pysen2sem.signals.hrv_frequency

::: pysen2sem.signals.hrv_nonlinear

::: pysen2sem.signals.sample_entropy

::: pysen2sem.signals.approximate_entropy

::: pysen2sem.signals.hrv_errors

## Respiration

Contactless respiration rate from the pulse (RIAV / RSA) or from chest/shoulder motion.

::: pysen2sem.signals.respiration_from_pulse

::: pysen2sem.signals.respiration_from_rri

::: pysen2sem.signals.respiration_rate_from_signal

::: pysen2sem.signals.respiration_from_motion

## Constants & default bands

Default frequency bands (Hz) and the rPPG method registry shared across the HR / HRV /
respiration functions.

::: pysen2sem.signals.ppg.constants
    options:
      members:
        - HR_BAND
        - RESP_BAND
        - HRV_VLF_BAND
        - HRV_LF_BAND
        - HRV_HF_BAND
        - RPPG_METHODS
        - DEFAULT_RPPG_METHOD
        - DETREND_CUTOFF
      show_if_no_docstring: true
      show_source: false
