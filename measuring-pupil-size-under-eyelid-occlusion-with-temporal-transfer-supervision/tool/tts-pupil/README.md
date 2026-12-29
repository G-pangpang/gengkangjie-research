# tts-pupil

Full-pupil diameter and centre from near-infrared eye video, frame by frame, also when the eyelid covers part of the
pupil. The tool applies the two networks trained with temporal-transfer supervision (TTS) in the paper *Measuring the
Pupil, Not Its Visible Part: Eyelid-Occlusion Bias in Pupillometry and Temporal-Transfer Supervision* (seed 0 of each).
No training or calibration is needed.

**See LICENSE.txt for the terms of use.** Not a medical device.

## Install

Python 3.9 or later. For a GPU, install the CUDA build of PyTorch first (https://pytorch.org).

    pip install ./tts-pupil
    tts-pupil --selftest

## Use

    tts-pupil recording.mp4                              # writes recording_pupil.csv
    tts-pupil recording.mp4 -o out.csv --overlay out.mp4 # also a video with the fitted ellipse
    tts-pupil frames_folder --fps 60                     # images, in file-name order

The upper eyelid must be at the top of the image. Use `--flip vertical` or `--flip rotate180` for cameras mounted
upside down, and check the first result with `--overlay`.

From Python:

    from tts_pupil import PupilEstimator, usable
    est = PupilEstimator()                 # GPU if available
    r = est.predict(frames)                # list of uint8 images, grey or BGR
    ok = usable(r['pupil_found'], fps=60)  # apply to the complete recording, not to chunks
    diameter = r['diameter_px'][ok]

## Output (one row per frame, lengths in pixels of the input image)

| Column | Meaning |
|---|---|
| `diameter_px` | area-equivalent diameter of the full pupil |
| `center_x`, `center_y` | centre of the full pupil; (0, 0) is the centre of the top-left pixel |
| `major_px`, `minor_px`, `angle_deg` | ellipse axes and direction of the major axis |
| `pupil_found` | 0 if the eye is judged closed or no pupil was found |
| `presence` | pupil-presence probability behind that decision |
| `usable` | 1 outside closed-eye frames and their padding: **analyse these rows** |
| `diameter_uncertainty_pct`, `center_uncertainty_px` | uncertainty predicted by the U-Net (only with `--model unet`) |
| `small_pupil_warning` | 1 if the pupil is smaller than the training data covered (see Limits) |

Values are also written for frames with `pupil_found` = 0. They are guesses and should not be analysed.

## Settings

- `--model ellseg` (default): EllSeg fine-tuned with TTS measures size and centre; the U-Net decides whether the eye is
  closed, because EllSeg reports a pupil on 93% of closed-eye frames.
- `--model unet`: one network, faster, with uncertainty. Its centre can lie below the true centre on unfamiliar cameras.
- `--padding-ms 17` (default): removes one frame at 60 Hz on either side of a closure. This met a 5% error criterion on
  our 60 Hz recordings. At other frame rates or on other cameras, use a longer padding or check it on your own data.
- `--closure-threshold 0.95` (default): fixed on validation subjects of the training camera. On another camera, frames
  with more than 80% of the pupil covered were judged closed in 14% of cases (5% of cases or fewer at lower coverage).
  A threshold of 0.5 lowers this to 4% but misses more closures.
- `--closed-column file.csv column`: adds your own eye-state signal, one row per frame, non-zero = closed.

## Speed

640 x 480 video: about 130 frames/s with the default setting and 580 with `--model unet` on an RTX 5070 (2.4 and
1.2 GB of GPU memory); about 10 and 40 frames/s on 8 CPU threads.

## Limits

- **Small pupils.** Radii below 26 px in a 640 px wide image were rare in training. Below that size the diameter of
  occluded pupils was overestimated, with both networks. If the eye fills only part of the image, crop the video around it.
- **Cameras.** Evaluated on near-eye infrared cameras at 60 Hz or below. Remote and desktop eye trackers, visible-light
  video and eyes with disease were not tested.
- **Other partial closures.** Rendered images were completed poorly under heavy coverage (Supplementary Note S11).
- **Agreement with the paper.** The tool uses full 32-bit precision; the paper used mixed precision. On the 2,375
  frames of the third device the diameters differed by a median of 0.1% and by less than 2% in 99% of frames; single
  heavily occluded frames differed more (up to 44% with EllSeg, 15% with the U-Net). Results do not depend on batch size
  or on CPU versus GPU beyond 0.1%.
- The size is in pixels. Converting to millimetres needs a calibration of your camera.
