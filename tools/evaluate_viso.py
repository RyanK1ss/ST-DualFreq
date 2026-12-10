"""VISO XML/MAT evaluation using the existing repository Hungarian matcher."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scipy.io import loadmat
from lib.utils.utils_eval import eval_metric


def load_detections(path, confidence):
    arr = np.asarray(loadmat(str(path))['A'], dtype=np.float64)
    if arr.size == 0:
        return np.empty((0, 5), dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 5 or not np.isfinite(arr).all():
        raise ValueError('{}: expected finite N x 5 [x1,y1,x2,y2,score] under key A'.format(path))
    # Filter rows with their own scores. The legacy evaluator sorted scores alone.
    return arr[arr[:, 4] > confidence]


def evaluate(data_dir, mat_dir, sequences, ious, confidence, allow_missing=False):
    output = {'confidence': confidence, 'aggregation': 'unweighted mean over sequences', 'thresholds': {}}
    for threshold in ious:
        rows = {}
        for sequence in sequences:
            annotations = Path(data_dir) / 'labeleddata20230227' / sequence / 'img1'
            xmls = sorted(annotations.glob('*.xml'))
            if not xmls:
                raise FileNotFoundError('No XML annotations in {}'.format(annotations))
            metric = eval_metric(iou_th=threshold, eval_mode='iou')
            missing = 0
            for xml in xmls:
                mat = Path(mat_dir) / sequence / (xml.stem + '.mat')
                if mat.is_file():
                    detections = load_detections(mat, confidence)
                elif allow_missing:
                    missing += 1
                    detections = np.empty((0, 5))
                else:
                    raise FileNotFoundError('{} (use --allow-missing only for intentionally absent predictions)'.format(mat))
                metric.update(metric.getGtFromXml(str(xml)), detections)
            rows[sequence] = dict(metric.get_result(), frames=len(xmls), missing_mats=missing)
        average = {key: float(np.mean([row[key] for row in rows.values()])) for key in ('recall', 'prec', 'f1')}
        output['thresholds'][str(threshold)] = {'per_sequence': rows, 'macro_average_percent': average}
    return output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', required=True)
    p.add_argument('--mat-dir', required=True)
    p.add_argument('--sequences', nargs='+', required=True, help='explicit sequence IDs, e.g. 002 003')
    p.add_argument('--ious', nargs='+', type=float, default=[0.05, 0.1, 0.2])
    p.add_argument('--conf', type=float, required=True, help='fixed confidence threshold for the intended experiment')
    p.add_argument('--allow-missing', action='store_true')
    p.add_argument('--output', help='optional JSON report')
    args = p.parse_args()
    if not 0 <= args.conf <= 1 or any(not 0 <= t <= 1 for t in args.ious):
        p.error('confidence and IoU thresholds must be in [0,1]')
    result = evaluate(args.data_dir, args.mat_dir, args.sequences, args.ious, args.conf, args.allow_missing)
    text = json.dumps(result, indent=2)
    print(text)
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + '\n', encoding='utf-8')

if __name__ == '__main__':
    main()
