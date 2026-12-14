#!/usr/bin/env python3
"""Calibrate using the existing ChArUco board (36.25 mm squares, 26.5 mm markers).
Board dimensions and dictionary must match the physical print; never guessed.
Requires OpenCV contrib >=4.8. Capture images interactively or read existing ones.
"""
from pathlib import Path
import argparse
import cv2
import numpy as np
from run_closed_loop import CameraSource


def make_board(cols, rows, dictionary, legacy=False):
    if cols < 3 or rows < 3:
        raise ValueError('Board dimensions must be at least 3 x 3 squares')
    if not hasattr(cv2.aruco, dictionary) or not dictionary.startswith('DICT_'):
        raise ValueError(f'Unknown OpenCV dictionary: {dictionary}')
    board = cv2.aruco.CharucoBoard((cols, rows), 0.03625, 0.0265,
                                   cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary)))
    if legacy:
        board.setLegacyPattern(True)
    return board


def collect(images, backend, source, width, height, fps, detector):
    images.mkdir(parents=True, exist_ok=True)
    cam = CameraSource(backend, source, width, height, fps)
    count = 0
    try:
        while True:
            ok, frame = cam.read()
            if not ok or frame is None:
                raise RuntimeError('Camera read failed')
            corners, ids, _, _ = detector.detectBoard(frame)
            n = 0 if ids is None else len(ids)
            vis = frame.copy()
            if n:
                cv2.aruco.drawDetectedCornersCharuco(vis, corners, ids)
            cv2.putText(vis, f'{n} corners | SPACE save | Q finish', (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, .6, (0,255,0), 2)
            cv2.imshow('Calibration', vis)
            key = cv2.waitKey(10) & 255
            if key in (ord('q'), 27): break
            if key == 32 and n >= 6:
                import time
                f = images / f'board_{time.time_ns()}.png'
                if not cv2.imwrite(str(f), frame): raise OSError(f'Cannot save {f}')
                count += 1
                print(f'Saved {f.name} ({n} corners)')
    finally:
        cam.close()
        cv2.destroyAllWindows()
    print(f'Captured {count} images')


def calibrate(images, board, detector):
    objects, points, names = [], [], []
    size = None
    for f in sorted(images.iterdir()):
        if f.suffix.lower() not in ('.png','.jpg','.jpeg','.bmp','.webp'): continue
        im = cv2.imread(str(f))
        if im is None: continue
        wh = (im.shape[1],im.shape[0])
        if size is None: size = wh
        if wh != size: raise ValueError(f'Mixed resolutions: {f} has {wh}, expected {size}')
        corners, ids, _, _ = detector.detectBoard(im)
        if ids is None or len(ids)<6 or board.checkCharucoCornersCollinear(ids):
            print(f'Skip {f.name}: insufficient/non-diverse corners'); continue
        obj, img = board.matchImagePoints(corners,ids)
        objects.append(obj); points.append(img); names.append(f.name)
    if len(objects)<10: raise RuntimeError(f'Only {len(objects)} usable images; need at least 10 (20–30 recommended)')
    rms,K,dist,rvecs,tvecs=cv2.calibrateCamera(objects,points,size,None,None)
    if not np.isfinite(rms) or not np.isfinite(K).all() or not np.isfinite(dist).all() or K[0,0]<=0 or K[1,1]<=0:
        raise RuntimeError('Invalid calibration result')
    for name,obj,img,rv,tv in zip(names,objects,points,rvecs,tvecs):
        pred,_=cv2.projectPoints(obj,rv,tv,K,dist)
        err=np.sqrt(np.mean(np.sum((pred.reshape(-1,2)-img.reshape(-1,2))**2,axis=1)))
        print(f'{name}: {err:.3f} px RMS')
    return rms,K,dist,size,len(objects)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cols',type=int,required=True,help='Number of chessboard squares horizontally')
    p.add_argument('--rows',type=int,required=True,help='Number of chessboard squares vertically')
    p.add_argument('--dictionary',required=True,help='Exact board dictionary, e.g. DICT_4X4_50 (example only)')
    p.add_argument('--legacy-pattern',action='store_true',help='For prints using pre-OpenCV-4.6 ChArUco pattern')
    p.add_argument('--images',type=Path,default=Path('calibration_images'))
    p.add_argument('--out',type=Path,default=Path('calibration.npz'))
    p.add_argument('--capture',action='store_true',help='Capture pictures in GUI first; SPACE saves')
    p.add_argument('--camera-backend',choices=['opencv','picamera2'],default='opencv')
    p.add_argument('--source',default='0'); p.add_argument('--width',type=int,default=640)
    p.add_argument('--height',type=int,default=480); p.add_argument('--fps',type=int,default=25)
    a=p.parse_args()
    board=make_board(a.cols,a.rows,a.dictionary,a.legacy_pattern)
    detector=cv2.aruco.CharucoDetector(board)
    if a.capture: collect(a.images,a.camera_backend,a.source,a.width,a.height,a.fps,detector)
    rms,K,dist,size,n=calibrate(a.images,board,detector)
    print(f'Calibration: {n} views at {size}, RMS {rms:.3f} px\nK=\n{K}\ndist={dist.ravel()}')
    if rms>1.0: print('WARNING: RMS > 1 px; recapture diverse, sharp board views before live navigation.')
    a.out.parent.mkdir(parents=True,exist_ok=True)
    np.savez(a.out,K=K,dist=dist,image_size=np.array(size),rms=rms,square_length_m=.03625,marker_length_m=.0265)
    print(f'Saved {a.out}')

if __name__=='__main__': main()
