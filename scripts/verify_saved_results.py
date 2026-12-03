"""Verify published configs, core hashes and metrics without datasets or checkpoints."""
from pathlib import Path
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lab3.common import sha256, source_manifest
from lab3.metrics import classification


def verify(root=ROOT):
    def read(path):
        return json.loads((root / path).read_text(encoding='utf-8'))

    protocol = read('results/freeze.json')
    if root == ROOT:
        assert source_manifest()['training_sha256'] == protocol['training_core_sha256']
    assert sha256(root / 'data/splits.npz') == protocol['split_sha256']
    assert sha256(root / 'data/metadata.json') == protocol['preprocessing_metadata_sha256']
    assert sha256(root / 'results/final_selection.json') == protocol['final_selection_sha256']
    labels = None
    for record in protocol['runs']:
        directory = root / 'runs' / record['id']
        assert sha256(directory / 'config.json') == record['config_sha256'], record['id']
        with np.load(directory / 'test_predictions.npz') as data:
            assert data['logits'].shape == (10000, 10), record['id']
            assert np.array_equal(data['source_indices'], np.arange(10000)), record['id']
            if labels is None:
                labels = data['labels'].copy()
            assert np.array_equal(data['labels'], labels), record['id']
            actual = classification(data['logits'], data['labels'])
        expected = json.loads((directory / 'test_metrics.json').read_text(encoding='utf-8'))
        for key in ['accuracy', 'macro_f1', 'nll', 'ece', 'aurc']:
            assert abs(actual[key] - expected[key]) < 1e-10, (record['id'], key)
        assert actual['confusion_matrix'] == expected['confusion_matrix'], record['id']
    assert (root / '李昕芮lab3.pdf').is_file()
    print(f"PASS: {len(protocol['runs'])} formal runs; 10000 predictions per run; "
          'metrics, confusion matrices, configurations and core hashes verified.')
    print('This check uses published arrays; checkpoint and original-image checks require local backups.')


if __name__ == '__main__':
    verify()
