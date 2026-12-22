# rPPG Heart Rate Validation

This page reports the heart rate error of the six rPPG methods of the framework on four
public databases, with one protocol for all of them. The measured pipeline is the
offline [`Face2PPG`][pysen2sem.signals.Face2PPG] pipeline of the
[Signals guide](../guides/signals.md#offline-the-face2ppg-pipeline). All numbers come
from one run of the library on 22 December 2026. The page is part of the
[validation of the framework](index.md).

The main results:

- On PURE and UBFC-rPPG the best method, POS, has a mean absolute error of 0.4 to
  1.0 bpm.
- On LGI-PPGI, which has head rotation, talking and exercise, the error of POS is
  4.9 bpm: 1.3 bpm at rest and 7.4 bpm during exercise.
- On COHFACE the methods fail in most recordings. Over the database the error of every
  method is larger than the error of a constant guess, and the correlation with the
  reference is close to zero.
- POS has the lowest error and is the default method of the framework.
- The normalized face has a modestly lower error than the other two regions of the
  framework. The difference appears when the face moves.
- The optional selection among spectral lobes lowers the error on COHFACE to the level
  of the constant guess and raises it on the other databases. The plain peak stays the
  default.

## Databases

| Database | Recordings | Participants | Video | Reference | Conditions |
| --- | ---: | ---: | --- | --- | --- |
| LGI-PPGI (Pilz et al., 2018) | 24 | 6 | 640 × 480, 25 fps, uncompressed | finger pulse oximeter, 60 Hz | resting, head rotation, talking, exercise in a gym |
| COHFACE (Heusch et al., 2017) | 160 | 40 | 640 × 480, 20 fps, MPEG-4 compression | contact PPG, 256 Hz | studio lamp, natural light |
| PURE (Stricker et al., 2014) | 59 | 10 | 640 × 480, 30 fps, lossless images | finger pulse oximeter, about 60 Hz | steady, talking, slow and fast translation, small and medium rotation |
| UBFC-rPPG 1 (Bobbia et al., 2019) | 8 | 8 | 640 × 480, about 29 fps, uncompressed | finger pulse oximeter | sitting still |
| UBFC-rPPG 2 (Bobbia et al., 2019) | 26 | 26 | 640 × 480, 23 to 30 fps, uncompressed | finger pulse oximeter | mathematical game with a time limit |

COHFACE uses the 160 recordings of its protocol file. PURE has 59 recordings in our
copy, recording 06-02 is not part of it. UBFC-rPPG 2 has 42 recordings. The table and
the results use the 26 recordings that the Face2PPG paper used, so that the two can be
compared. On all 42 recordings the error of POS is 0.9 ± 1.0 bpm.

Review the licence and the access terms of each database at its official source before
you download or use it. The databases are not part of this repository.

## Protocol

1. **Region.** The face is detected on the first frame and followed with the face mesh.
   Each frame is warped to the normalized face, and the mean color of the normalized
   face is one sample. The face was measured in every frame of 274 recordings and in
   at least 99.4 % of the frames of the other three, all of LGI-PPGI.
2. **Time base.** The color trace and the contact PPG are put on the same even time
   grid at the frame rate of the video. The time stamps of the frames are used where
   the database gives them (PURE, UBFC-rPPG, LGI-PPGI). The oximeter file of LGI-PPGI
   has no time stamps. We take its rate as 60 Hz and its start as 1.9 s before the first
   frame. Both values were estimated from the data: the number of samples over the
   duration of the long videos, and the delay at which the pulse waveform of the face
   matches the waveform of the oximeter.
3. **Pulse signal.** [`rgb_to_bvp`][pysen2sem.signals.rgb_to_bvp] applies the method to
   the whole color trace, removes the slow trend (smoothness priors, λ = 10) and filters
   the result to 0.75 to 4 Hz with a zero-phase Butterworth filter of order 6.
4. **Heart rate.** [`bvp_to_hr`][pysen2sem.signals.bvp_to_hr] takes windows of 10 s
   every second. The heart rate of a window is the peak of its Welch spectrum between
   0.75 and 4 Hz (45 to 240 bpm). The reference heart rate is computed with the same
   function from the contact PPG of the database. The heart rate values that the
   oximeters report are not used.
5. **Constant guess.** As a floor, each recording is also scored with one constant
   value, the mean reference heart rate of the other participants of the database. A
   method with an error near this value and a correlation near zero does not measure
   the heart rate.

The heart rate of a window does not depend on the windows before it, and the heart rate
series is not smoothed. The methods have no trained parameters, and no setting was tuned
on these databases. Two choices were made with these recordings: the default method and
the order of the filtering. The numbers below are therefore not an independent test of
these two choices.

## Metrics

Each recording gives two heart rate series over the same windows: the estimate from the
face and the reference from the contact PPG. With `e` the estimate and `r` the
reference of a window, the metrics of one recording are:

| Metric | Definition | Reading |
| --- | --- | --- |
| MAE | mean of `abs(e - r)` over the windows, in bpm | Average error of one window |
| RMSE | square root of the mean of `(e - r)²`, in bpm | As the MAE, with more weight on large errors. A value far above the MAE means a few windows with a large error |
| Bias | mean of `e - r`, in bpm | Negative when the estimate is below the reference on average |
| PCC | Pearson correlation coefficient between `e` and `r` over the windows | Whether the estimate follows the changes of the heart rate inside the recording |

The value of a database is computed over its recordings, and every recording has the
same weight whatever its length:

- **MAE ± SD**: mean and standard deviation of the MAE of the recordings,
- **RMSE** and **bias**: mean over the recordings,
- **PCC**: median over the recordings,
- **MAE under 2 bpm** and **under 5 bpm**: share of the recordings with an MAE below
  that value. It separates a method that is slightly wrong everywhere from a method
  that fails in a part of the recordings.

Two remarks help to read the numbers. The PCC of a recording in which the heart rate
hardly changes is low even for a correct estimate, so it is informative mostly together
with the MAE. The comparison of two methods on the same recordings uses the Wilcoxon
signed-rank test on the paired MAE of the recordings, and p is its two-sided p-value.

## Results

MAE ± SD in bpm, and the median PCC after the slash. The number of recordings is in
brackets.

| Method | LGI-PPGI (24) | COHFACE (160) | PURE (59) | UBFC-rPPG 1 (8) | UBFC-rPPG 2 (26) |
| --- | ---: | ---: | ---: | ---: | ---: |
| POS | 4.9 ± 5.3 / 0.56 | 12.0 ± 7.5 / 0.09 | 0.6 ± 1.4 / 0.97 | 0.4 ± 0.2 / 0.98 | 1.0 ± 1.2 / 0.98 |
| CHROM | 6.3 ± 6.1 / 0.34 | 13.1 ± 6.3 / 0.03 | 0.6 ± 1.4 / 0.97 | 0.8 ± 0.7 / 0.95 | 1.0 ± 1.3 / 0.97 |
| LGI | 7.3 ± 7.3 / 0.39 | 11.5 ± 7.5 / 0.08 | 0.8 ± 1.7 / 0.97 | 0.9 ± 0.9 / 0.93 | 1.8 ± 2.2 / 0.96 |
| OMIT | 7.5 ± 7.1 / 0.33 | 11.6 ± 7.5 / 0.09 | 0.8 ± 1.7 / 0.97 | 0.9 ± 0.9 / 0.93 | 1.9 ± 2.3 / 0.96 |
| LAB | 8.0 ± 6.9 / 0.21 | 13.9 ± 7.0 / 0.04 | 2.6 ± 7.4 / 0.94 | 0.8 ± 0.9 / 0.98 | 2.6 ± 3.2 / 0.92 |
| GREEN | 15.3 ± 13.6 / 0.11 | 11.3 ± 7.8 / 0.11 | 6.6 ± 14.2 / 0.76 | 5.7 ± 4.9 / 0.46 | 4.8 ± 8.1 / 0.74 |
| Constant guess | 17.2 ± 12.0 | 10.2 ± 5.9 | 17.5 ± 18.5 | 13.4 ± 7.7 | 17.8 ± 9.8 |

We can observe three groups of databases.

On PURE and UBFC-rPPG, where the video is not compressed and the participants sit in
front of the camera, POS, CHROM, LGI and OMIT stay below 2 bpm and their heart rate
series follow the reference (median PCC of 0.93 or more). GREEN, which has no
compensation of motion or illumination, has an error of 4.8 to 6.6 bpm.

On LGI-PPGI the error is higher for every method. POS has the lowest error, 4.9 bpm,
and GREEN is close to the constant guess (15.3 against 17.2 bpm).

On COHFACE the error of every method (11.3 to 13.9 bpm) is higher than the error of the
constant guess (10.2 bpm), and the median PCC is 0.11 or less. This is probably due to
the compression of its videos, which is known to degrade the pulse signal (McDuff et
al., 2017). The two lighting conditions differ. With natural light the methods fail: at
most 1 % of the recordings have an error under 2 bpm. With the studio lamp a part of
the recordings is measured. GREEN has an error under 2 bpm in 26 % of them and POS in
15 %, and GREEN is the only method whose error is lower than the constant guess of that
condition (7.9 against 10.5 bpm, p = 0.007, Wilcoxon signed-rank test).

### All metrics by database

One table for each database, with the normalized face and the plain peak. The number of
recordings is in brackets.

=== "LGI-PPGI (24)"

    | Method | MAE ± SD (bpm) | RMSE (bpm) | Bias (bpm) | PCC, median | MAE under 2 bpm | MAE under 5 bpm |
    | --- | ---: | ---: | ---: | ---: | ---: | ---: |
    | POS | 4.9 ± 5.3 | 9.7 | -2.3 | 0.56 | 29 % | 75 % |
    | CHROM | 6.3 ± 6.1 | 12.3 | -2.9 | 0.34 | 33 % | 50 % |
    | LGI | 7.3 ± 7.3 | 12.9 | -3.1 | 0.39 | 29 % | 50 % |
    | OMIT | 7.5 ± 7.1 | 13.8 | -2.9 | 0.33 | 29 % | 42 % |
    | LAB | 8.0 ± 6.9 | 13.5 | -4.7 | 0.21 | 25 % | 38 % |
    | GREEN | 15.3 ± 13.6 | 19.5 | -11.2 | 0.11 | 21 % | 29 % |
    | Constant guess | 17.2 ± 12.0 | 18.2 | -0.0 |  | 4 % | 21 % |

=== "COHFACE (160)"

    | Method | MAE ± SD (bpm) | RMSE (bpm) | Bias (bpm) | PCC, median | MAE under 2 bpm | MAE under 5 bpm |
    | --- | ---: | ---: | ---: | ---: | ---: | ---: |
    | POS | 12.0 ± 7.5 | 17.5 | -0.3 | 0.09 | 8 % | 18 % |
    | CHROM | 13.1 ± 6.3 | 17.9 | -0.9 | 0.03 | 1 % | 6 % |
    | LGI | 11.5 ± 7.5 | 15.9 | -2.5 | 0.08 | 8 % | 20 % |
    | OMIT | 11.6 ± 7.5 | 16.0 | -2.4 | 0.09 | 8 % | 21 % |
    | LAB | 13.9 ± 7.0 | 18.8 | -1.7 | 0.04 | 2 % | 8 % |
    | GREEN | 11.3 ± 7.8 | 17.5 | +0.7 | 0.11 | 14 % | 29 % |
    | Constant guess | 10.2 ± 5.9 | 10.6 | +0.0 |  | 6 % | 23 % |

=== "PURE (59)"

    | Method | MAE ± SD (bpm) | RMSE (bpm) | Bias (bpm) | PCC, median | MAE under 2 bpm | MAE under 5 bpm |
    | --- | ---: | ---: | ---: | ---: | ---: | ---: |
    | POS | 0.6 ± 1.4 | 1.4 | -0.2 | 0.97 | 93 % | 98 % |
    | CHROM | 0.6 ± 1.4 | 1.4 | -0.3 | 0.97 | 93 % | 98 % |
    | LGI | 0.8 ± 1.7 | 1.8 | -0.3 | 0.97 | 92 % | 95 % |
    | OMIT | 0.8 ± 1.7 | 1.8 | -0.3 | 0.97 | 92 % | 95 % |
    | LAB | 2.6 ± 7.4 | 4.5 | -1.6 | 0.94 | 81 % | 92 % |
    | GREEN | 6.6 ± 14.2 | 9.7 | -3.6 | 0.76 | 59 % | 71 % |
    | Constant guess | 17.5 ± 18.5 | 17.8 | -0.0 |  | 7 % | 31 % |

=== "UBFC-rPPG 1 (8)"

    | Method | MAE ± SD (bpm) | RMSE (bpm) | Bias (bpm) | PCC, median | MAE under 2 bpm | MAE under 5 bpm |
    | --- | ---: | ---: | ---: | ---: | ---: | ---: |
    | POS | 0.4 ± 0.2 | 0.8 | +0.2 | 0.98 | 100 % | 100 % |
    | CHROM | 0.8 ± 0.7 | 2.1 | -0.2 | 0.95 | 88 % | 100 % |
    | LGI | 0.9 ± 0.9 | 2.5 | -0.2 | 0.93 | 88 % | 100 % |
    | OMIT | 0.9 ± 0.9 | 2.5 | -0.2 | 0.93 | 88 % | 100 % |
    | LAB | 0.8 ± 0.9 | 2.2 | -0.2 | 0.98 | 88 % | 100 % |
    | GREEN | 5.7 ± 4.9 | 12.5 | -2.8 | 0.46 | 25 % | 62 % |
    | Constant guess | 13.4 ± 7.7 | 14.1 | -0.0 |  | 0 % | 0 % |

=== "UBFC-rPPG 2 (26)"

    | Method | MAE ± SD (bpm) | RMSE (bpm) | Bias (bpm) | PCC, median | MAE under 2 bpm | MAE under 5 bpm |
    | --- | ---: | ---: | ---: | ---: | ---: | ---: |
    | POS | 1.0 ± 1.2 | 2.3 | -0.3 | 0.98 | 88 % | 96 % |
    | CHROM | 1.0 ± 1.3 | 2.3 | -0.3 | 0.97 | 88 % | 96 % |
    | LGI | 1.8 ± 2.2 | 4.5 | -1.3 | 0.96 | 69 % | 88 % |
    | OMIT | 1.9 ± 2.3 | 4.5 | -1.3 | 0.96 | 69 % | 88 % |
    | LAB | 2.6 ± 3.2 | 6.1 | -2.0 | 0.92 | 65 % | 77 % |
    | GREEN | 4.8 ± 8.1 | 9.0 | -4.0 | 0.74 | 50 % | 73 % |
    | Constant guess | 17.8 ± 9.8 | 18.7 | -0.0 |  | 0 % | 8 % |

On LGI-PPGI the bias of every method is negative. The estimate is below the reference
in the exercise videos above all (-6.5 bpm for POS, at a mean heart rate of 110 bpm) and
in the talking videos (-4.2 bpm). On COHFACE the RMSE of the methods (15.9 to
18.8 bpm) is far above the RMSE of the constant guess (10.6 bpm): single windows jump
to wrong peaks.

### By condition

MAE ± SD in bpm over the recordings of each condition.

| Database | Condition | Recordings | POS | CHROM | LGI | OMIT | LAB | GREEN |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| LGI-PPGI | resting | 6 | 1.3 ± 1.6 | 1.1 ± 1.0 | 1.1 ± 1.0 | 1.1 ± 1.0 | 1.4 ± 1.7 | 1.6 ± 1.6 |
| LGI-PPGI | rotation | 6 | 4.8 ± 4.2 | 6.3 ± 3.6 | 5.6 ± 3.3 | 6.0 ± 3.0 | 6.0 ± 2.8 | 9.3 ± 5.3 |
| LGI-PPGI | talk | 6 | 6.2 ± 4.2 | 4.8 ± 2.3 | 7.6 ± 5.2 | 8.1 ± 4.5 | 10.8 ± 4.7 | 21.0 ± 7.6 |
| LGI-PPGI | gym | 6 | 7.4 ± 8.0 | 13.2 ± 7.6 | 15.1 ± 9.2 | 15.0 ± 9.2 | 13.6 ± 8.9 | 29.5 ± 14.6 |
| PURE | steady | 10 | 1.5 ± 3.1 | 1.5 ± 3.1 | 1.5 ± 3.1 | 1.5 ± 3.1 | 1.4 ± 2.5 | 4.9 ± 8.6 |
| PURE | talking | 9 | 0.9 ± 1.2 | 0.8 ± 0.9 | 1.8 ± 2.6 | 1.8 ± 2.6 | 4.1 ± 6.8 | 10.7 ± 16.9 |
| PURE | slow translation | 10 | 0.2 ± 0.1 | 0.3 ± 0.1 | 0.2 ± 0.1 | 0.2 ± 0.1 | 0.3 ± 0.1 | 1.8 ± 3.1 |
| PURE | fast translation | 10 | 0.5 ± 0.7 | 0.5 ± 0.7 | 0.5 ± 0.7 | 0.5 ± 0.7 | 0.5 ± 0.7 | 2.3 ± 4.2 |
| PURE | small rotation | 10 | 0.3 ± 0.2 | 0.3 ± 0.1 | 0.2 ± 0.1 | 0.2 ± 0.1 | 3.8 ± 9.6 | 8.2 ± 22.3 |
| PURE | medium rotation | 10 | 0.4 ± 0.5 | 0.4 ± 0.4 | 0.3 ± 0.2 | 0.3 ± 0.2 | 5.8 ± 13.8 | 12.5 ± 18.4 |
| COHFACE | lamp | 80 | 9.1 ± 6.8 | 12.5 ± 6.2 | 9.3 ± 7.2 | 9.4 ± 7.2 | 12.1 ± 6.7 | 7.9 ± 7.0 |
| COHFACE | natural | 80 | 14.8 ± 7.2 | 13.7 ± 6.4 | 13.8 ± 7.2 | 13.7 ± 7.2 | 15.7 ± 7.0 | 14.6 ± 7.0 |

At rest all six methods are within 1.6 bpm on LGI-PPGI. The methods separate when the
face moves. During exercise POS has about half the error of the other methods
(7.4 against 13.2 to 15.1 bpm), and while talking CHROM is the best method (4.8 bpm).
The talking recordings of LGI-PPGI are the hardest case in which a method still works:
the error of POS (6.2 bpm) is close to the constant guess of that condition (7.4 bpm)
and its median PCC is 0.19.

The steady recordings of PURE have a higher error than its motion recordings, with the
same value for the five best methods. The cause is the reference and the lower limit of
the band, see [Limitations](#limitations).

### Default method

Over the 117 recordings of LGI-PPGI, PURE and UBFC-rPPG, POS has the lowest mean error.
The table gives the mean MAE of each method, its difference to POS, the share of
recordings in which POS has the lower error, and the p-value of a Wilcoxon signed-rank
test on the paired errors.

| Method | Mean MAE (bpm) | Difference to POS (bpm) | Recordings where POS is better | p |
| --- | ---: | ---: | ---: | ---: |
| POS | 1.58 | | | |
| CHROM | 1.89 | +0.32 | 63 % | 0.01 |
| LGI | 2.35 | +0.78 | 50 % | 0.021 |
| OMIT | 2.40 | +0.82 | 50 % | 0.042 |
| LAB | 3.59 | +2.01 | 78 % | 5.2e-13 |
| GREEN | 7.96 | +6.38 | 94 % | 5e-18 |

The advantage of POS over CHROM, LGI and OMIT is modest and comes mostly from the
recordings with motion. COHFACE is left out of this table because the methods fail in
most of its recordings. With COHFACE included, POS still has the lowest mean error over
the 277 recordings (7.58 bpm), but LGI (7.65 bpm, p = 0.66) and OMIT (7.69 bpm,
p = 0.76) are not different from it. CHROM, LAB and GREEN have 8.37, 9.55 and 9.87 bpm.

The framework uses the method with the best validated result as its default, so
`DEFAULT_RPPG_METHOD` is `"POS"`. The other five methods remain available under their
names.

### Region of interest

The framework has three ways to measure the color of the skin: the normalized face of
[`Face2PPG`][pysen2sem.signals.Face2PPG], the skin mask of
[`FaceSkinExtractor`][pysen2sem.signals.FaceSkinExtractor] (SegFace), and the forehead
and cheek boxes that [`HeartRateEstimator`][pysen2sem.signals.HeartRateEstimator] takes
from a face box.

The boxes were measured in all recordings. Over the 117 recordings of LGI-PPGI, PURE and
UBFC-rPPG the error of POS is 1.58 bpm with the normalized face and 2.26 bpm with the
boxes. The normalized face has the lower error in 62 % of the recordings (p = 0.0002,
Wilcoxon signed-rank test).

The skin mask was measured in 52 recordings: LGI-PPGI without the exercise videos, and
UBFC-rPPG. The mask is computed every third frame, as in `examples/rppg_vitals.py`. The
table gives MAE ± SD in bpm and the median PCC on these 52 recordings.

| Region, POS | LGI-PPGI resting (6) | LGI-PPGI rotation (6) | LGI-PPGI talk (6) | UBFC-rPPG 1 (8) | UBFC-rPPG 2 (26) | All (52) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Normalized face | 1.3 ± 1.6 / 0.91 | 4.8 ± 4.2 / 0.49 | 6.2 ± 4.2 / 0.19 | 0.4 ± 0.2 / 0.98 | 1.0 ± 1.2 / 0.98 | 2.0 ± 2.9 / 0.96 |
| SegFace skin mask | 1.3 ± 1.6 / 0.85 | 4.1 ± 1.9 / 0.24 | 11.2 ± 6.5 / -0.03 | 0.5 ± 0.2 / 0.98 | 0.9 ± 0.9 / 0.98 | 2.5 ± 4.1 / 0.95 |
| Forehead and cheek boxes | 1.5 ± 2.0 / 0.91 | 5.8 ± 3.5 / 0.27 | 7.8 ± 6.4 / 0.20 | 0.5 ± 0.2 / 0.98 | 1.0 ± 1.1 / 0.97 | 2.3 ± 3.5 / 0.94 |

| Region, CHROM | LGI-PPGI resting (6) | LGI-PPGI rotation (6) | LGI-PPGI talk (6) | UBFC-rPPG 1 (8) | UBFC-rPPG 2 (26) | All (52) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Normalized face | 1.1 ± 1.0 / 0.87 | 6.3 ± 3.6 / 0.16 | 4.8 ± 2.3 / 0.25 | 0.8 ± 0.7 / 0.95 | 1.0 ± 1.3 / 0.97 | 2.0 ± 2.6 / 0.91 |
| SegFace skin mask | 1.3 ± 1.5 / 0.84 | 4.1 ± 3.0 / 0.20 | 9.9 ± 6.2 / -0.03 | 0.9 ± 0.8 / 0.95 | 1.1 ± 1.5 / 0.97 | 2.5 ± 3.8 / 0.89 |
| Forehead and cheek boxes | 1.4 ± 2.0 / 0.90 | 5.0 ± 3.1 / 0.35 | 9.0 ± 7.5 / 0.11 | 1.6 ± 2.9 / 0.97 | 1.9 ± 3.9 / 0.98 | 3.0 ± 4.6 / 0.94 |

When the person sits still, the three regions give similar errors. They differ when the
face moves. With head rotation the skin mask has the lowest error for both methods
(4.1 bpm). While the person talks, the normalized face has about half the error of the
skin mask (6.2 against 11.2 bpm for POS, 4.8 against 9.9 bpm for CHROM). We did not
study the cause. Each activity has six recordings, so the differences by activity are
indications.

Over the 52 recordings the advantage of the normalized face over the skin mask is modest
for POS (0.5 bpm, lower error in 67 % of the recordings, p = 0.011) and not significant
for CHROM (0.5 bpm, p = 0.12). The skin mask also costs one pass of a segmentation
network for each mask: about 70 ms for a frame of 640 × 480 pixels on the GPU of this
run (RTX 2080 SUPER), against about 18 ms per frame for the whole path of the normalized
face. The exercise videos of LGI-PPGI, PURE and COHFACE were not measured with the skin
mask.

### Order of the filtering

All methods receive the unfiltered color trace, and the pulse is detrended and filtered
afterwards. The original Face2PPG code filtered the three color channels before OMIT.
[`rgb_to_bvp`][pysen2sem.signals.rgb_to_bvp] keeps that order as `filtering="pre"`, and
its error is higher on every database:

| OMIT | LGI-PPGI | COHFACE | PURE | UBFC-rPPG 1 | UBFC-rPPG 2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Filter after the method (default) | 7.5 ± 7.1 / 0.33 | 11.6 ± 7.5 / 0.09 | 0.8 ± 1.7 / 0.97 | 0.9 ± 0.9 / 0.93 | 1.9 ± 2.3 / 0.96 |
| Filter before the method | 14.5 ± 14.5 / 0.13 | 12.2 ± 7.5 / 0.08 | 10.0 ± 14.0 / 0.24 | 2.5 ± 3.7 / 0.86 | 11.4 ± 16.2 / 0.43 |

OMIT builds its orthogonal basis from the color trace itself. In the unfiltered trace
the first direction of this basis is the color of the skin. After the filter the trace
holds no color level, so this direction is arbitrary.

### Selection among spectral lobes

The main protocol takes the highest peak of the spectrum of each window.
[`bvp_to_hr`][pysen2sem.signals.bvp_to_hr] and
[`Face2PPG`][pysen2sem.signals.Face2PPG] also accept `selection="lobes"`. With this
option the heart rate of a window is chosen among the three strongest lobes of its
spectrum with the estimates of the earlier windows
([`select_lobe`][pysen2sem.signals.select_lobe]). The rules are a port of the heart
rate estimation of the original Face2PPG evaluation code, and their constants were set
by hand. The table compares the two selections with the same pulse signals and the same
reference, which stays the plain peak of the contact PPG.

| Method | Selection | LGI-PPGI | COHFACE | PURE | UBFC-rPPG 1 | UBFC-rPPG 2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| POS | peak | 4.9 ± 5.3 / 0.56 | 12.0 ± 7.5 / 0.09 | 0.6 ± 1.4 / 0.97 | 0.4 ± 0.2 / 0.98 | 1.0 ± 1.2 / 0.98 |
|  | lobes | 4.7 ± 5.0 / 0.59 | 9.3 ± 6.1 / 0.11 | 1.9 ± 4.8 / 0.96 | 0.6 ± 0.4 / 0.98 | 1.2 ± 1.6 / 0.98 |
| CHROM | peak | 6.3 ± 6.1 / 0.34 | 13.1 ± 6.3 / 0.03 | 0.6 ± 1.4 / 0.97 | 0.8 ± 0.7 / 0.95 | 1.0 ± 1.3 / 0.97 |
|  | lobes | 5.5 ± 5.1 / 0.39 | 10.4 ± 5.5 / 0.07 | 1.9 ± 5.2 / 0.97 | 0.9 ± 0.7 / 0.96 | 1.2 ± 1.8 / 0.97 |
| LGI | peak | 7.3 ± 7.3 / 0.39 | 11.5 ± 7.5 / 0.08 | 0.8 ± 1.7 / 0.97 | 0.9 ± 0.9 / 0.93 | 1.8 ± 2.2 / 0.96 |
|  | lobes | 6.1 ± 5.9 / 0.53 | 9.2 ± 6.4 / 0.10 | 2.0 ± 5.2 / 0.96 | 1.0 ± 0.9 / 0.95 | 2.0 ± 2.3 / 0.96 |
| OMIT | peak | 7.5 ± 7.1 / 0.33 | 11.6 ± 7.5 / 0.09 | 0.8 ± 1.7 / 0.97 | 0.9 ± 0.9 / 0.93 | 1.9 ± 2.3 / 0.96 |
|  | lobes | 6.2 ± 5.8 / 0.53 | 9.2 ± 6.3 / 0.11 | 2.0 ± 5.3 / 0.96 | 1.1 ± 0.8 / 0.94 | 2.0 ± 2.3 / 0.96 |
| LAB | peak | 8.0 ± 6.9 / 0.21 | 13.9 ± 7.0 / 0.04 | 2.6 ± 7.4 / 0.94 | 0.8 ± 0.9 / 0.98 | 2.6 ± 3.2 / 0.92 |
|  | lobes | 6.9 ± 6.2 / 0.33 | 10.9 ± 5.9 / 0.05 | 4.0 ± 9.2 / 0.94 | 0.9 ± 0.6 / 0.95 | 2.7 ± 3.0 / 0.91 |
| GREEN | peak | 15.3 ± 13.6 / 0.11 | 11.3 ± 7.8 / 0.11 | 6.6 ± 14.2 / 0.76 | 5.7 ± 4.9 / 0.46 | 4.8 ± 8.1 / 0.74 |
|  | lobes | 13.7 ± 12.4 / 0.13 | 8.7 ± 5.9 / 0.15 | 7.2 ± 14.5 / 0.69 | 4.8 ± 4.4 / 0.61 | 4.6 ± 8.2 / 0.80 |

The effect depends on the database.

- **LGI-PPGI, PURE and UBFC-rPPG.** Over these 117 recordings the plain peak is better.
  For POS the mean error is 1.58 bpm with the peak and 2.19 bpm with the lobes, and the
  selection has the higher error in 85 % of the recordings (p < 0.001). On PURE the
  error rises from 0.6 to 1.9 bpm. Four recordings with a heart rate of 45 to 49 bpm
  account for this: their error rises by 9 to 18 bpm, and without them the error is
  0.6 bpm with the lobes against 0.4 bpm with the peak. On LGI-PPGI alone the selection
  lowers the error of every method, slightly for POS (4.9 to 4.7 bpm) and by 0.8 to
  1.6 bpm for the others.
- **COHFACE.** The selection lowers the error of every method, for POS from 12.0 to
  9.3 bpm, in 84 % of the recordings. The median PCC stays at 0.15 or less, and the
  error is at the level of the constant guess (10.2 bpm). The series is smoother and
  stays closer to its own past values, which lowers the error when the spectrum has no
  clear peak. It is not a better measurement of the heart rate.

The plain peak therefore stays the default. It has the lower error over the 117
recordings of the databases on which the methods work, and it keeps the windows
independent, so that a failure is visible in the series. The selection among lobes is available for comparison with
results that were obtained with it.

## Comparison with the Face2PPG paper

Table I of the Face2PPG paper (Álvarez Casado and Bordallo López, 2023) reports the same
six methods on the same databases for its *Normalized* pipeline, which is the pipeline
measured here. The table repeats the results of this page, with both selections of the
spectral peak, next to the numbers of the paper.

| Method | Source | LGI-PPGI | COHFACE | PURE | UBFC-rPPG 1 | UBFC-rPPG 2 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| POS | PySen2Sem, peak | 4.9 ± 5.3 / 0.56 | 12.0 ± 7.5 / 0.09 | 0.6 ± 1.4 / 0.97 | 0.4 ± 0.2 / 0.98 | 1.0 ± 1.2 / 0.98 |
| | PySen2Sem, lobes | 4.7 ± 5.0 / 0.59 | 9.3 ± 6.1 / 0.11 | 1.9 ± 4.8 / 0.96 | 0.6 ± 0.4 / 0.98 | 1.2 ± 1.6 / 0.98 |
| | Paper | 8.7 ± 8.4 / 0.50 | 9.4 ± 4.8 / 0.10 | 1.5 ± 2.7 / 0.85 | 1.2 ± 0.4 / 0.94 | 1.4 ± 1.5 / 0.95 |
| CHROM | PySen2Sem, peak | 6.3 ± 6.1 / 0.34 | 13.1 ± 6.3 / 0.03 | 0.6 ± 1.4 / 0.97 | 0.8 ± 0.7 / 0.95 | 1.0 ± 1.3 / 0.97 |
| | PySen2Sem, lobes | 5.5 ± 5.1 / 0.39 | 10.4 ± 5.5 / 0.07 | 1.9 ± 5.2 / 0.97 | 0.9 ± 0.7 / 0.96 | 1.2 ± 1.8 / 0.97 |
| | Paper | 6.9 ± 5.8 / 0.47 | 9.5 ± 4.3 / -0.03 | 1.7 ± 2.1 / 0.78 | 1.5 ± 0.5 / 0.88 | 2.0 ± 2.8 / 0.95 |
| LGI | PySen2Sem, peak | 7.3 ± 7.3 / 0.39 | 11.5 ± 7.5 / 0.08 | 0.8 ± 1.7 / 0.97 | 0.9 ± 0.9 / 0.93 | 1.8 ± 2.2 / 0.96 |
| | PySen2Sem, lobes | 6.1 ± 5.9 / 0.53 | 9.2 ± 6.4 / 0.10 | 2.0 ± 5.2 / 0.96 | 1.0 ± 0.9 / 0.95 | 2.0 ± 2.3 / 0.96 |
| | Paper | 8.8 ± 7.3 / 0.42 | 9.2 ± 4.3 / -0.01 | 2.6 ± 3.5 / 0.63 | 1.8 ± 0.6 / 0.76 | 3.6 ± 5.3 / 0.85 |
| OMIT | PySen2Sem, peak | 7.5 ± 7.1 / 0.33 | 11.6 ± 7.5 / 0.09 | 0.8 ± 1.7 / 0.97 | 0.9 ± 0.9 / 0.93 | 1.9 ± 2.3 / 0.96 |
| | PySen2Sem, lobes | 6.2 ± 5.8 / 0.53 | 9.2 ± 6.3 / 0.11 | 2.0 ± 5.3 / 0.96 | 1.1 ± 0.8 / 0.94 | 2.0 ± 2.3 / 0.96 |
| | Paper | 9.0 ± 8.0 / 0.39 | 10.6 ± 5.2 / -0.06 | 2.2 ± 3.2 / 0.80 | 1.4 ± 0.5 / 0.91 | 3.4 ± 5.3 / 0.87 |
| LAB | PySen2Sem, peak | 8.0 ± 6.9 / 0.21 | 13.9 ± 7.0 / 0.04 | 2.6 ± 7.4 / 0.94 | 0.8 ± 0.9 / 0.98 | 2.6 ± 3.2 / 0.92 |
| | PySen2Sem, lobes | 6.9 ± 6.2 / 0.33 | 10.9 ± 5.9 / 0.05 | 4.0 ± 9.2 / 0.94 | 0.9 ± 0.6 / 0.95 | 2.7 ± 3.0 / 0.91 |
| | Paper | 8.0 ± 6.9 / 0.44 | 10.1 ± 4.7 / -0.03 | 5.9 ± 7.5 / 0.49 | 1.9 ± 1.4 / 0.79 | 5.3 ± 5.7 / 0.62 |
| GREEN | PySen2Sem, peak | 15.3 ± 13.6 / 0.11 | 11.3 ± 7.8 / 0.11 | 6.6 ± 14.2 / 0.76 | 5.7 ± 4.9 / 0.46 | 4.8 ± 8.1 / 0.74 |
| | PySen2Sem, lobes | 13.7 ± 12.4 / 0.13 | 8.7 ± 5.9 / 0.15 | 7.2 ± 14.5 / 0.69 | 4.8 ± 4.4 / 0.61 | 4.6 ± 8.2 / 0.80 |
| | Paper | 13.2 ± 9.7 / 0.23 | 13.1 ± 7.5 / -0.03 | 12.4 ± 13.5 / 0.22 | 7.5 ± 4.4 / 0.46 | 9.0 ± 8.6 / 0.29 |

With the plain peak, the framework has a lower error than the paper on PURE and on both
parts of UBFC-rPPG for all six methods. On LGI-PPGI it has a lower error for POS, CHROM,
LGI and OMIT, the same error for LAB and a higher error for GREEN. On COHFACE it has a
higher error for five methods and a lower error for GREEN.

The evaluation code of the paper selected the heart rate among spectral lobes, as the
option of the previous section does. With this option the two sets of numbers are close
on COHFACE (9.3 against 9.4 bpm for POS, 9.2 against 9.2 bpm for LGI) and on PURE for
POS, CHROM, LGI and OMIT (1.9 to 2.0 bpm against 1.5 to 2.6 bpm). The selection explains
most of the difference between the two implementations on COHFACE. On LGI-PPGI and on
UBFC-rPPG the framework has a lower or equal error with either selection, except for
GREEN on LGI-PPGI. On COHFACE all three sets of numbers lie within 4 bpm of the constant
guess (10.2 bpm), with a correlation of 0.15 or less.

The numbers of the paper come from another implementation of the same pipeline: a
detector of 68 landmarks, FIR filters with Kaiser windows, and its own readers of the
databases. The paper reports the correlation of the envelope of the heart rate, so the
correlation columns are not exactly the same quantity. The table therefore shows the
level of agreement between two implementations. It is not a reproduction of the paper,
and we did not isolate the contribution of the other differences.

By activity on LGI-PPGI, the errors of POS (1.3, 4.8, 6.2 and 7.4 bpm for resting,
rotation, talk and gym) are close to the errors that Table II of the paper reports for
its *Multi-region* pipeline (1.3, 5.1, 5.8 and 7.5 bpm). The dynamic selection of
regions of that pipeline is not part of the framework yet.

## Limitations

- **Compressed video.** The methods fail in most recordings of COHFACE. A heart rate
  from strongly compressed video should not be trusted without a check of the signal
  quality.
- **Heart rates near 45 bpm.** The band starts at 0.75 Hz, which is 45 bpm. Three
  participants of PURE have recordings with a heart rate of 45 to 50 bpm. In three of
  these recordings the reference locks to the second harmonic in 22 of 194 windows. In
  those windows the estimate from the face is within about 1 bpm of the heart rate that
  the oximeter reports, and the reference is about 40 bpm away from it. Two of these recordings are
  steady recordings, with errors of 9.9 and 3.7 bpm. The other eight steady recordings
  have errors of 0.35 bpm or less. A heart rate under 45 bpm cannot be measured with
  this band at all.
- **Talking and exercise.** The error grows to 6 to 7 bpm for the best method, and the
  heart rate series follows the reference only loosely while the person talks.
- **Small databases.** The databases have 6 to 40 participants, and they do not cover
  skin tones, ages or lighting in a balanced way. The numbers describe these databases.
- **The plain spectral peak.** No tracking over time is applied by default. A single
  window can jump to a wrong peak, and the user of the framework sees that jump. The
  [selection among lobes](#selection-among-spectral-lobes) smooths such jumps and has
  its own failures at low heart rates.
- **Offline.** The pipeline processes a whole recording. The online
  [`HeartRateEstimator`][pysen2sem.signals.HeartRateEstimator] was not part of this
  validation.
- **Heart rate only.** Heart rate variability and respiration from the pulse signal are
  not validated here.

## Reproducing the numbers

| Item | Value |
| --- | --- |
| Date of the run | 22 December 2026 |
| Library | PySen2Sem, development branch after `f5fca13`, with the rPPG module of this release |
| Entry points | [`Face2PPG`][pysen2sem.signals.Face2PPG] for the color traces, [`rgb_to_bvp`][pysen2sem.signals.rgb_to_bvp] and [`bvp_to_hr`][pysen2sem.signals.bvp_to_hr] with their default settings |
| Environment | Python 3.11, PyTorch 2.12, OpenCV 5.1, Linux |
| Hardware | 16 CPU cores, one RTX 2080 SUPER (8 GB) |
| Recordings | 277 in the protocol, 501,995 frames with the recordings outside the protocol |
| Random elements | None. The methods and the protocol are deterministic |

The readers of the four databases and the scripts that produce the tables are not part
of the repository yet. The databases themselves cannot be redistributed. With a color
trace and a contact PPG on the same time grid, the numbers of one recording follow from
three calls:

```python
from pysen2sem.signals import bandpass_filter, bvp_to_hr, hr_errors, rgb_to_bvp

bvp = rgb_to_bvp(rgb, fps, "POS")                        # rgb: (3, N), rows R, G, B
estimate, _ = bvp_to_hr(bvp, fps)                        # windows of 10 s every second
reference, _ = bvp_to_hr(bandpass_filter(ppg, 0.75, 4.0, fps), fps)
print(hr_errors(estimate, reference))                    # MAE, RMSE, MAPE and Pearson correlation
```

## References

- Álvarez Casado, C. and Bordallo López, M. Face2PPG: An unsupervised pipeline for
  blood volume pulse extraction from faces. IEEE Journal of Biomedical and Health
  Informatics 27(11), 2023.
- Bobbia, S., Macwan, R., Benezeth, Y., Mansouri, A. and Dubois, J. Unsupervised skin
  tissue segmentation for remote photoplethysmography. Pattern Recognition Letters 124,
  2019.
- de Haan, G. and Jeanne, V. Robust pulse rate from chrominance-based rPPG. IEEE
  Transactions on Biomedical Engineering 60(10), 2013.
- Heusch, G., Anjos, A. and Marcel, S. A reproducible study on remote heart rate
  measurement. arXiv:1709.00962, 2017.
- McDuff, D., Blackford, E. and Estepp, J. The impact of video compression on remote
  cardiac pulse measurement using imaging photoplethysmography. IEEE International
  Conference on Automatic Face and Gesture Recognition, 2017.
- Pilz, C., Zaunseder, S., Krajewski, J. and Blazek, V. Local group invariance for heart
  rate estimation from face videos in the wild. IEEE Conference on Computer Vision and
  Pattern Recognition Workshops, 2018.
- Stricker, R., Müller, S. and Gross, H.-M. Non-contact video-based pulse rate
  measurement on a mobile service robot. IEEE International Symposium on Robot and
  Human Interactive Communication, 2014.
- Tarvainen, M., Ranta-aho, P. and Karjalainen, P. An advanced detrending method with
  application to HRV analysis. IEEE Transactions on Biomedical Engineering 49(2), 2002.
- Verkruysse, W., Svaasand, L. and Nelson, J. Remote plethysmographic imaging using
  ambient light. Optics Express 16(26), 2008.
- Wang, W., den Brinker, A., Stuijk, S. and de Haan, G. Algorithmic principles of remote
  PPG. IEEE Transactions on Biomedical Engineering 64(7), 2017.
- Yang, Y., Liu, C., Yu, H., Shao, D., Tsow, F. and Tao, N. Motion robust remote
  photoplethysmography in CIELab color space. Journal of Biomedical Optics 21(11), 2016.
