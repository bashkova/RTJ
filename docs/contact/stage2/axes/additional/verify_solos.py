"""Reproduce the additional isolated PWM 10 registration against four video clips.

Run with rtj on PYTHONPATH. Uses raw Yandex file names or R2_1.mp4, R3_1.mp4,
R3_2.mp4 and R3_3.mp4. Only the recorded video byte ranges are authenticated.
"""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import av
import cv2 as cv
import numpy as np
from rtj.contact.check_axes import audit, FIELDS


def read_tracks(folder, meta):
    arrays = {}
    for key, digest in meta['channels'].items():
        file = folder / ('data_' + key + '_' + meta['name'] + '.csv')
        if sha256(file.read_bytes()).hexdigest() != digest:
            raise ValueError(f'Unexpected SHA-256 for {file.name}')
        v = np.loadtxt(file, delimiter=',')
        if not np.all(np.isfinite(v)) or v.shape != (1501,):
            raise ValueError(f'Unexpected contents in {file.name}')
        arrays[key] = v
    if not np.allclose(arrays['time'], np.arange(1501)/25, atol=1e-8, rtol=0):
        raise ValueError('Unexpected tracking grid')
    xy = np.column_stack((arrays['x'], arrays['y']))
    cm = np.column_stack((arrays['x_scaled'], arrays['y_scaled']))
    scale = np.median(xy/cm)
    if not np.allclose(xy, cm*scale, atol=1e-9, rtol=0):
        raise ValueError('No common metric scale')
    return xy, cm, arrays['ang'], scale


def detect(video, meta):
    if video.stat().st_size != meta['size']:
        raise ValueError(f'Unexpected byte count for {video.name}')
    with video.open('rb') as f:
        for start, n, expected in meta['parts']:
            f.seek(start)
            if sha256(f.read(n)).hexdigest() != expected:
                raise ValueError(f'Unexpected SHA-256 for {video.name} at byte {start}')
    det = cv.aruco.ArucoDetector(cv.aruco.getPredefinedDictionary(cv.aruco.DICT_7X7_1000))
    rows = []
    with av.open(str(video)) as c:
        s = c.streams.video[0]
        if s.average_rate != 25 or s.frames != meta['frames']:
            raise ValueError('Frame rate or recorded video duration mismatch')
        for k, frame in enumerate(c.decode(s)):
            if k < 59:
                continue
            if (frame.width, frame.height) != (3840, 2160) or abs(frame.time*25-k) > 1e-6:
                raise ValueError(f'Frame index mismatch {k}')
            roi = frame.to_ndarray(format='gray')[680:1480,1520:2320]
            markers, ids, _ = det.detectMarkers(roi)
            if ids is None or ids.ravel().tolist() != [meta['marker']]:
                raise ValueError(f'No unique marker in {video.name} at {k}')
            points = markers[0].reshape(4,2) + [1520,680]
            v = ((points[1]-points[0]) + (points[2]-points[3]))/2
            theta = np.rad2deg(np.arctan2(-v[1],v[0]))
            rows.append([k,*points.mean(axis=0),theta,meta['marker'],np.linalg.norm(v)])
            if k == 159:
                break
    if len(rows) != 101:
        raise ValueError('Incomplete central fragment')
    return np.array(rows)


def wrap(x):
    return (x+180.) % 360. - 180.


def compare(code, meta, seen, channels):
    xy, cm, angle, scale = channels
    frames = seen[:,0].astype(int)
    scores = {}
    for offset in range(38,59):
        err = xy[frames-offset] - seen[:,1:3]
        scores[offset] = float(np.sqrt(np.mean(np.sum(err**2,axis=1))))
    best, second = sorted(scores, key=scores.get)[:2]
    # The registration is based on positions only. No angle or expected
    # orientation is used in picking the offset or any pair of frames.
    if scores[best] >= 1 or scores[second] - scores[best] < .25:
        raise ValueError(f'Ambiguous frame alignment in {code}')
    source = 'N1_PWM10_' + code
    out = []
    for i in range(len(frames)-8):
        j = i+8
        a, b = frames[i]-best, frames[j]-best
        for seq in (seen[i:j+1,3], angle[a:b+1]):
            step = wrap(np.diff(seq))
            if np.abs(step).sum() >= 180 or np.abs(step).max() >= 90:
                raise ValueError('Potential aliasing in ' + source)
        record = [source,meta['marker'],frames[i],frames[j],*seen[i,1:3],*seen[j,1:3],
                  wrap(seen[j,3]-seen[i,3]),*cm[a],*cm[b],wrap(angle[b]-angle[a])]
        out.append(dict(zip(FIELDS,record)))
    summary = dict(label=source, scale_px_cm=float(scale), offset=best,
                   rmse_px=scores[best], marker_id=meta['marker'])
    diagnostic = dict(label=source, timings=scores, nearest_alternative=second,
                      median_edge_px=np.median(seen[:,5]),
                      median_video_turn_deg=float(np.median(wrap(np.diff(seen[:,3])))))
    return out,summary,diagnostic


def save(file, rows):
    with file.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f, fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def run(videos,tracks,out):
    cv.setNumThreads(1)
    manifest=json.loads(Path(__file__).with_name('manifest.json').read_text())
    summaries, pairs, diag = [],[],[]
    for code,meta in manifest.items():
        video = videos / meta['name']
        if not video.exists():
            video = videos / (code+'.mp4')
        seen = detect(video,meta)
        rows, summary, diagnostic = compare(code,meta,seen,read_tracks(tracks,meta))
        pairs.extend(rows)
        summaries.append(summary)
        diag.append(diagnostic)
    reports=audit(pairs)
    if len(reports)!=4 or any(row['status'] != 'resolved' for row in reports):
        raise ValueError('Insufficient sign checks')
    out.mkdir(exist_ok=True,parents=True)
    save(out/'summary.csv',summaries)
    save(out/'pairs.csv',pairs)
    save(out/'report.csv',reports)
    (out/'alignment.json').write_text(json.dumps(diag,indent=2)+'\n')
    print('Four isolated videos aligned. Verify report.csv for the sign of each axis.')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('videos',type=Path)
    p.add_argument('tracks',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    run(args.videos,args.tracks,args.out)
