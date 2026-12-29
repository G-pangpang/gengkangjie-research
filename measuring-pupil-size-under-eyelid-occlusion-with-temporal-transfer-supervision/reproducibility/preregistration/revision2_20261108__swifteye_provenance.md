# Swift-Eye test data: provenance and label-only audit (2026-11-08)

No model has been run on these data. Only labels were read, plus 8 images viewed with their annotations.

## Source

- **Link**: the `test_data` link in the official Swift-Eye repository README (github.com/ztysdu/Swift-Eye), a Google Drive file.
- **Download**: 2026-11-08, with the user's approval ("先核实再下载").
- **Local path**: `data/external/swifteye_test/test_data.zip`. The archive has not been extracted; files are read from it directly.
- **File**: `test_data.zip`, 305,811,014 bytes, SHA-256 `1352BB06F9F71CC18787D02EB4D6F9272478430DEEAE0451C0107AA06A6CC304`.
- **Licence**:
  - The repository states none for the data; MMRotate code inside it is Apache-2.0.
  - The images come from EV-Eye, which is CC BY-NC 4.0 (github.com/Ningreka/EV-Eye).
  - Use: evaluation and reported numbers with citation. Print images only with attribution and for non-commercial use.
- **Safety**: no executable or pickle files; no absolute or parent-directory paths.

## Contents

- **Layout**: `test_data/<user>/<left|right>/<session>/<seq>/{images/*.png, images/timestamp.txt, annotations/*.txt, events/0000001.npz}`.
  - 48 users, 643 sequences of 5 consecutive frames (25 fps, 40 ms apart), 3,215 images of 346×260 px (DAVIS346 frames).
- **Annotations**: 2,375 frames have one. Each gives `poly`, the 4 corners of the oriented bounding box of the full pupil ellipse, and `occlusion_ratio`.
- **Occlusion of annotated frames**:

  | Occlusion | Frames |
  |---|---|
  | ≥ 0.5 | 800 (279 of them ≥ 0.8) |
  | 0.25–0.5 | 352 |
  | < 0.25 | 1,223 |

- **Pupil radius √(ab)**: 5th / 50th / 95th percentile 11.2 / 15.2 / 20.7 px at 346 px, or about 21 / 28 / 38 px at 640×480 scale. Most pupils are at or below the lower end of the IREye4Task training range (5th percentile 26 px).

## How independent is the reference

- **Shape copying**: 787 heavily occluded frames (occlusion ≥ 0.5) have an annotated open frame (< 0.25) in the same sequence. For 295 of them (37%), the axes are identical to that open frame; 84 are identical in centre as well.
- **Differences to the nearest open frame**: diameter median 1.6% (90th percentile 10.7%); centre median 2.2 px (90th percentile 16 px).
- **Consecutive open-open pairs**: diameter differs by a median 1.9%; 11 of 231 pairs have identical axes.
- **Conclusion**: human amodal annotation by an independent group, made with neighbouring frames in view (the Swift-Eye paper describes inferring the hidden part from shape consistency over time). It is a third device and untouched data, but it is not free of the temporal assumption for size; centres were often adjusted by hand.

## Domain

- **Framing**: wide-field near-eye frames. The eye occupies a small part of the image, with low pupil–iris contrast, many glints and visible electrodes.
- **Gap to IREye4Task**: large. Any evaluation needs a fixed preprocessing rule (crop and scale) chosen on a development subset of users before the remaining users are tested once.
