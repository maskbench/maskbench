# Leak + identity protocol

The pose metrics in MaskBench ask how well a pose estimator works on masked video. This protocol asks two different questions about the masking itself:

1. **Leaks.** Does a person or a face show through the mask?
2. **Identity.** Do the IDs that come with the masks stay with the same person? Does an ID ever move to another person?

Identity matters whenever IDs decide what is shown. One example is keeping the teacher visible in a classroom recording while the children are masked. If the teacher's ID moves to a child, the child is shown.

## Input

For each video:

- **The original, unmasked video.**
- **One mask file per masking method:** an `.npz` file with an integer array `labels` of shape (frames, height, width). In it, 0 means not masked and any other value is the ID of the person under that pixel. A method that does not track people can write 1 everywhere it masks; set `ids: false` for it in the config.
- **Optional ground truth** in MOT text format, `frame,id,x,y,w,h`, with frames counted from 1. This is needed for IDF1, ID switches, ID transfers and the keep-visible scores.

## Leak scores

A pose model (the "probe") finds people in the original video. For every person with at least 3 confident keypoints:

- **Person leak:** less than half of their confident keypoints are under the mask.
- **Face leak:** a confident face keypoint (nose, eyes, ears) is not under the mask.

The report counts the frames with at least one leak and the frames with at least one face leak. Masks are widened by 2 pixels first, so a keypoint on the mask edge does not count. The probe can miss people as well, so these counts are a lower bound.

It also counts **leaked people**: each person in each frame who leaks, with their share of all person-frames found by the probe (and the same for face leaks). In a crowd, one small person far away makes the whole frame a leak frame, so on MOT17-09 even the best method leaked in 47% of frames. The per-person count still separates the methods there.

## Identity scores

Without ground truth the report gives:

- the number of IDs;
- the number of IDs shorter than 1 second;
- suspected transfers: moments where an ID's box jumps further than its own size. These are candidates to check by eye, not confirmed errors.

With ground truth the report adds:

| Score | Meaning |
|---|---|
| IDF1 | Identity F1 (Ristani et al. 2016): how much of the video each person keeps one ID |
| ID switches | a person is picked up by a different ID than before |
| ID transfers | an ID is picked up by a different person than before; this is the error that shows the wrong person in keep-visible mode |
| merged IDs | IDs that cover more than one person over the video |
| fragmented people | people covered by more than one ID over the video |

## Cases

Every video can name a case. The names follow the masking templates in the MaskingOPS interface, plus an emergency case. The case sets which scores lead the report (see `src/deid/cases.py`).

| Case | Situation | Scores that lead |
|---|---|---|
| clinical | movement studies, everyone masked | leaks, face leaks |
| emergency | hospital and emergency footage, fast movement, occlusion | leaks, face leaks |
| interview | one or two seated people | face leaks |
| focus_group | several seated people who talk in turn | face leaks, ID switches, ID transfers |
| gesture | face and body masked, hands visible | face leaks |
| classroom | teacher visible, children masked | protected leaks, protected face leaks, ID transfers, teacher hidden |
| crowd | public spaces, many small people | leaked people, face-leaked people |

For **keep-visible** cases, list the ground-truth IDs that should stay visible under `keep_visible`. The protocol then splits the leak check in two:

- **Protected leaks:** someone who should be masked shows through. People the ground truth does not list count as protected, so a missing annotation can only make the score stricter.
- **Kept person hidden:** someone who should stay visible is mostly masked. This is lost utility, not a privacy error.

## Running it

Put a `leak_identity` section in a config file (see `config/leak-identity.yml`), set `MASKBENCH_CONFIG_FILE` to it and run MaskBench as usual. When this section is present, MaskBench runs only this protocol. The results go to `<output>/leak-identity/<name>/`:

- `results.json`: all numbers plus the frame indices of every leak, switch and transfer;
- `report.md`: the tables.

Each video is reported under its file name. To score the same video under two cases, list it twice: the second entry is reported as `<file name> (<case>)`, or under the `name` you give the entry. The pose probe runs once per video file.

### Public test data: MOT17

`src/scripts/fetch_mot17_sequence.py` downloads one MOT17 training sequence and writes a video plus person-only ground truth in the format above. MOT17 is licensed CC BY-NC-SA 3.0 (non-commercial; cite Milan et al. 2016 and Dendorfer et al. 2021). Example:

```
python src/scripts/fetch_mot17_sequence.py MOT17-09 assets/datasets/mot17
```

`config/leak-identity-mot17.yml` scores masks for that sequence. The MOT17 server is slow (one 18-second sequence took about 3 hours here), so on a server it can be quicker to download MOT17.zip once and unpack it.

## Check against an earlier trial

On a 45-second hospital clip (1125 frames, 6 people), the protocol reproduces the leak counts of the December 2026 detector trial exactly for all five masking methods:

- ByteTrack: 51 leak frames, 192 face-leak frames;
- SAM2: 46 / 189;
- McByte++: 68 / 198;
- BoT-SORT with relaxed re-ID: 63 / 196;
- every detection masked: 43 / 187.

The only suspected transfer for BoT-SORT is the ID switch found by eye at 42 s. The clip itself is not part of MaskBench because its licence has not been checked.

## Limits

- The probe's own errors count as part of the result: a person the probe misses cannot leak.
- Suspected transfers are a screening aid. Only ground truth gives confirmed switches and transfers.
- Re-identification attacks on the masked output (can someone still be recognised?) are not part of this protocol yet.
